"""Unit tests for the one-command live model runner (paralysis_pipeline.run)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from paralysis_pipeline import articulatory
from paralysis_pipeline import run as run_mod
from paralysis_pipeline.data import N_CLASSES, N_FEATURES, Trial
from paralysis_pipeline.decode import NGramLM
from paralysis_pipeline.hybrid import HybridConfig, HybridDecoder
from paralysis_pipeline.hybrid_train import HybridTrainConfig
from paralysis_pipeline.model import ModelConfig, PhonemeDecoder
from paralysis_pipeline.preprocessing import (
    GlobalStandardizer,
    SessionStandardizer,
    SessionVocabulary,
)


class _TinyDataset:
    """Minimal in-memory dataset compatible with evaluate() and evaluate_hybrid()."""

    def __init__(self, trials: list[Trial]) -> None:
        self._trials = {t.trial_id: t for t in trials}

    def ids(self, split: str | None = None) -> list[str]:
        return list(self._trials)

    def info(self, trial_id: str) -> Trial:
        return self._trials[trial_id]

    def get(self, trial_id: str) -> Trial:
        return self._trials[trial_id]

    def load(self, trial_id: str) -> Trial:
        return self._trials[trial_id]

    def iter_batches(self, ids, batch_size, vocabulary, standardizer, shuffle=False, seed=0):
        from paralysis_pipeline.preprocessing import make_batch

        for start in range(0, len(ids), batch_size):
            batch = [self._trials[tid] for tid in ids[start : start + batch_size]]
            yield make_batch(batch, vocabulary, standardizer)


def _make_trial(trial_num: int, session: str, frames: int = 32, seed: int = 0) -> Trial:
    rng = np.random.default_rng(seed)
    return Trial(
        session=session,
        block=0,
        trial=trial_num,
        source_split="test",
        features=rng.standard_normal((frames, N_FEATURES)).astype(np.float32),
        phonemes=np.array([1, 2, 3, 40], dtype=np.int64),
        sentence="hello",
    )


def test_find_gpu_python(tmp_path: Path) -> None:
    assert run_mod.find_gpu_python(tmp_path) is None
    win_py = tmp_path / "artifacts" / ".venv-gpu" / "Scripts" / "python.exe"
    win_py.parent.mkdir(parents=True)
    win_py.write_bytes(b"")
    assert run_mod.find_gpu_python(tmp_path) == win_py


def _gpu_backends(monkeypatch, *, gpu=False, rocm=False, xpu=False, mps=False) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _idx: "Mock GPU")
    monkeypatch.setattr(run_mod, "_rocm_build", lambda: rocm)
    monkeypatch.setattr(run_mod, "_xpu_available", lambda: xpu)
    monkeypatch.setattr(run_mod, "_xpu_label", lambda: "Intel oneAPI XPU (Mock Arc)")
    monkeypatch.setattr(run_mod, "_mps_available", lambda: mps)


def test_resolve_device_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    assert run_mod.resolve_device("cpu") == ("cpu", "CPU")
    with pytest.raises(ValueError, match="device must be"):
        run_mod.resolve_device("tpu")

    _gpu_backends(monkeypatch)
    assert run_mod.resolve_device("auto") == ("cpu", run_mod.NO_GPU_LABEL)
    for device, message in [
        ("cuda", "CUDA requested"),
        ("rocm", "AMD ROCm requested"),
        ("xpu", "Intel oneAPI XPU requested"),
        ("oneapi", "Intel oneAPI XPU requested"),
        ("mps", "MPS requested"),
    ]:
        with pytest.raises(ValueError, match=message):
            run_mod.resolve_device(device)

    _gpu_backends(monkeypatch, mps=True)
    assert run_mod.resolve_device("auto") == ("mps", "Apple Silicon MPS (Metal GPU)")
    assert run_mod.resolve_device("mps") == ("mps", "Apple Silicon MPS (Metal GPU)")

    _gpu_backends(monkeypatch, gpu=True, mps=True, xpu=True)
    assert run_mod.resolve_device("auto") == ("cuda", "CUDA (Mock GPU)")
    assert run_mod.resolve_device("cuda") == ("cuda", "CUDA (Mock GPU)")
    with pytest.raises(ValueError, match="AMD ROCm requested"):
        run_mod.resolve_device("rocm")


def test_resolve_device_distinguishes_amd_rocm_from_nvidia(monkeypatch) -> None:
    _gpu_backends(monkeypatch, gpu=True, rocm=True)
    assert run_mod.resolve_device("auto") == ("cuda", "AMD ROCm (Mock GPU)")
    assert run_mod.resolve_device("rocm") == ("cuda", "AMD ROCm (Mock GPU)")
    with pytest.raises(ValueError, match="use --device rocm"):
        run_mod.resolve_device("cuda")


def test_resolve_device_selects_intel_xpu_before_mps(monkeypatch) -> None:
    _gpu_backends(monkeypatch, xpu=True, mps=True)
    expected = ("xpu", "Intel oneAPI XPU (Mock Arc)")
    assert run_mod.resolve_device("auto") == expected
    assert run_mod.resolve_device("xpu") == expected
    assert run_mod.resolve_device("oneapi") == expected


def test_backend_probes_tolerate_builds_without_rocm_or_xpu(monkeypatch) -> None:
    def fake_torch(**attributes):
        monkeypatch.setattr(run_mod, "_torch", lambda: SimpleNamespace(**attributes))

    fake_torch(version=SimpleNamespace(hip="6.2"))
    assert run_mod._rocm_build() is True
    fake_torch(version=SimpleNamespace())
    assert run_mod._rocm_build() is False

    fake_torch()
    assert run_mod._xpu_available() is False
    assert run_mod._xpu_label() == "Intel oneAPI XPU"

    def broken():
        raise RuntimeError("no driver")

    fake_torch(xpu=SimpleNamespace(is_available=broken, get_device_name=lambda _i: broken()))
    assert run_mod._xpu_available() is False
    assert run_mod._xpu_label() == "Intel oneAPI XPU"
    fake_torch(xpu=SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i: "Arc"))
    assert run_mod._xpu_available() is True
    assert run_mod._xpu_label() == "Intel oneAPI XPU (Arc)"


def test_gpu_environment_is_tried_only_when_the_requested_gpu_is_missing(monkeypatch) -> None:
    _gpu_backends(monkeypatch)
    assert [run_mod.wants_gpu_environment(d) for d in ("auto", "cuda", "rocm", "xpu")] == [
        True,
        True,
        True,
        True,
    ]
    assert not run_mod.wants_gpu_environment("cpu")
    assert not run_mod.wants_gpu_environment("mps")
    _gpu_backends(monkeypatch, gpu=True, rocm=True)
    assert not run_mod.wants_gpu_environment("auto")
    assert not run_mod.wants_gpu_environment("rocm")
    assert run_mod.wants_gpu_environment("cuda")
    _gpu_backends(monkeypatch, xpu=True)
    assert not run_mod.wants_gpu_environment("xpu")
    assert not run_mod.wants_gpu_environment("oneapi")
    assert run_mod.wants_gpu_environment("rocm")


def test_main_reports_an_unavailable_device_without_a_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _gpu_backends(monkeypatch)
    monkeypatch.setenv("PARALYSIS_RUN_NO_REEXEC", "1")
    assert run_mod.main(["--device", "rocm"]) == 1
    assert "AMD ROCm requested" in capsys.readouterr().err


def test_load_decode_settings_and_sentences(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    assert run_mod.load_decode_settings(missing) == run_mod.FROZEN_D2_SETTINGS

    no_key = tmp_path / "no_key.json"
    no_key.write_text(json.dumps({"other": 1}), encoding="utf-8")
    assert run_mod.load_decode_settings(no_key) == run_mod.FROZEN_D2_SETTINGS

    valid = tmp_path / "metrics.json"
    valid.write_text(
        json.dumps({"settings": {"blank_penalty": 0.5, "lm_weight": 1.2, "word_bonus": 2}}),
        encoding="utf-8",
    )
    assert run_mod.load_decode_settings(valid) == {
        "blank_penalty": 0.5,
        "lm_weight": 1.2,
        "word_bonus": 2.0,
    }

    csv_path = tmp_path / "trials.csv"
    csv_path.write_text("trial_id,sentence\nt1,hello world\nt2,good morning\n", encoding="utf-8")
    assert run_mod.load_sentences(csv_path) == {"t1": "hello world", "t2": "good morning"}


def test_select_trial_ids_full_and_quick() -> None:
    ids = [f"d1_t{i}" for i in range(6)] + [f"d2_t{i}" for i in range(2)]
    sessions = {tid: tid.split("_")[0] for tid in ids}

    eval_all, ctx_all = run_mod.select_trial_ids(ids, sessions, per_day=None)
    assert eval_all == ids
    assert ctx_all == ids

    eval_q, ctx_q = run_mod.select_trial_ids(ids, sessions, per_day=2, context_prefix=3)
    assert eval_q == ["d1_t3", "d1_t4", "d2_t0", "d2_t1"]
    assert ctx_q == ["d1_t0", "d1_t1", "d1_t2", "d1_t3", "d1_t4", "d2_t0", "d2_t1"]

    with pytest.raises(ValueError, match="per_day must be positive"):
        run_mod.select_trial_ids(ids, sessions, per_day=0)


def test_ensure_release_asset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    existing = tmp_path / "best.pt"
    existing.write_bytes(b"ok")
    assert run_mod.ensure_release_asset(existing, "tag") is True

    missing = tmp_path / "sub" / "best.pt"
    assert run_mod.ensure_release_asset(missing, "tag", download=False) is False

    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: None)
    assert run_mod.ensure_release_asset(missing, "tag", download=True) is False

    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: "gh")

    def fake_ok(cmd, check=False):
        missing.write_bytes(b"downloaded")
        return SimpleNamespace(returncode=0)

    assert run_mod.ensure_release_asset(missing, "tag", runner=fake_ok) is True

    missing2 = tmp_path / "sub2" / "best.pt"
    assert (
        run_mod.ensure_release_asset(
            missing2, "tag", runner=lambda cmd, check=False: SimpleNamespace(returncode=1)
        )
        is False
    )


def test_build_session_timeline(tmp_path: Path) -> None:
    test_days = [{"session": "t15.2024.01.12", "n_trials": 2, "per": 0.05, "success": 0.95}]
    fallback = run_mod.build_session_timeline(tmp_path / "missing.csv", test_days)
    assert fallback[0]["split"] == "test"

    splits = tmp_path / "splits.csv"
    splits.write_text(
        "trial_id,split_standard\n"
        "t15.2023.08.11_b00_t000,train\n"
        "t15.2023.08.11_b00_t001,excluded\n"
        "t15.2023.12.08_b00_t000,val\n"
        "t15.2024.01.12_b00_t000,test\n",
        encoding="utf-8",
    )
    timeline = run_mod.build_session_timeline(splits, test_days)
    assert [(r["session"], r["split"], r["per"]) for r in timeline] == [
        ("t15.2023.08.11", "train", None),
        ("t15.2023.12.08", "val", None),
        ("t15.2024.01.12", "test", 0.05),
    ]


def test_per_day_breakdown_and_samples_and_reports() -> None:
    records = [
        {
            "trial_id": "t1",
            "session": "2024-01-12",
            "reference": [1, 2, 3, 4],
            "system_errors": 1,
            "words": ["hi"],
        },
        {
            "trial_id": "t2",
            "session": "2024-01-12",
            "reference": [1, 2],
            "system_errors": 0,
            "words": ["ok"],
        },
        {
            "trial_id": "t3",
            "session": "2024-01-14",
            "reference": [],
            "system_errors": 0,
            "words": [],
        },
    ]
    days = run_mod.per_day_breakdown(records, errors_key="system_errors")
    assert len(days) == 2
    assert days[0]["session"] == "2024-01-12"
    assert days[0]["per"] == pytest.approx(1 / 6)
    assert days[1]["per"] == 0.0

    sentences = {"t1": "hi there", "t2": "ok", "t3": ""}
    base_records = [{"trial_id": "t1", "reference": [1, 2, 3, 4], "errors": 2}]
    samples = run_mod.collect_samples(records, sentences, baseline_records=base_records, count=2)
    assert len(samples) == 2
    assert samples[0]["predicted_sentence"] == "hi"
    assert samples[0]["baseline_per"] == pytest.approx(0.5)
    assert run_mod.collect_samples(records, sentences, count=0) == []

    greedy_only = [{"trial_id": "t1", "session": "s1", "reference": [1, 2], "errors": 1}]
    greedy_samples = run_mod.collect_samples(greedy_only, sentences, count=1)
    assert greedy_samples[0]["predicted_sentence"] == "(greedy phonemes only)"

    results = [
        run_mod.ModelResult(
            "Tomris-Hybrid (A1, D2 + LM)",
            "D2",
            5_314_883,
            10,
            40,
            0.065,
            0.935,
            12.3,
            "cuda",
            wer=0.10,
            is_main=True,
        ),
        run_mod.ModelResult(
            "Tomris-Hybrid (A1, D0 greedy)", "D0", 5_314_883, 10, 40, 0.097, 0.903, 5.1, "cuda"
        ),
        run_mod.ModelResult("GRU (width 96)", "D0", 191_785, 10, 40, 0.488, 0.512, 1.2, "cuda"),
    ]
    text = run_mod.format_terminal_report(
        results,
        days,
        samples,
        device_label="CUDA (RTX 4060)",
        mode_label="Quick",
        skipped=["Tomris-Preview"],
    )
    assert "Tomris-Hybrid (A1, D2 + LM) *" in text
    assert "* Tomris-Hybrid (A1, D2 + LM) —" in text
    assert "93.50%" in text
    assert "Day-State Encoder (DSE)" in text
    assert "Skipped: Tomris-Preview" in text

    html_doc = run_mod.render_html_report(
        results, days, samples, device_label="CUDA (RTX 4060)", mode_label="Quick"
    )
    assert "Day-State Encoder (DSE)" in html_doc
    assert "<!doctype html>" in html_doc
    assert "Tomris-Hybrid" in html_doc
    assert "MAIN" in html_doc


def test_live_evaluators_and_lm_decode_on_synthetic_data(tmp_path: Path) -> None:
    trials = [_make_trial(i, "t15.2024.01.12", seed=i) for i in range(2)]
    dataset = _TinyDataset(trials)
    ids = dataset.ids()

    # 1. Baseline checkpoint evaluation
    vocab = SessionVocabulary.from_sessions(["t15.2024.01.12"], unseen="dedicated")
    scaler = SessionStandardizer().fit(trials)
    base_cfg = ModelConfig(architecture="gru", hidden=16, layers=1)
    base_model = PhonemeDecoder(base_cfg, len(vocab.sessions))
    base_ckpt = tmp_path / "base.pt"
    torch.save(
        {
            "format_version": 1,
            "model_config": {
                "architecture": base_cfg.architecture,
                "hidden": base_cfg.hidden,
                "layers": base_cfg.layers,
                "dropout": base_cfg.dropout,
                "session_dropout": base_cfg.session_dropout,
                "array_gates": base_cfg.array_gates,
                "multiscale": base_cfg.multiscale,
            },
            "vocabulary": vocab.to_json(),
            "standardizer": scaler.to_json(),
            "weights": base_model.state_dict(),
        },
        base_ckpt,
    )
    base_res, base_records = run_mod.evaluate_baseline_checkpoint(
        run_mod.BaselineSpec("GRU-tiny", base_ckpt), dataset, ids, device="cpu"
    )
    assert base_res.n_trials == 2
    assert len(base_records) == 2

    # 2. Hybrid checkpoint evaluation
    h_cfg = HybridConfig(
        backbone="gru",
        width=16,
        stages=1,
        patch_kernel=4,
        patch_stride=2,
        dse="none",
        articulatory_head=False,
        intermediate_ctc=False,
        blank_calibration=False,
    )
    h_train = HybridTrainConfig(steps=1, eval_every=1, batch_size=2, bank_frames=4, eval_context=2)
    g_scaler = GlobalStandardizer().fit(trials)
    h_model = HybridDecoder(h_cfg)
    h_ckpt = tmp_path / "hybrid.pt"
    torch.save(
        {
            "format": "tomris-hybrid-1",
            "articulatory_sha256": articulatory.TABLE_SHA256,
            "model_config": {
                "backbone": h_cfg.backbone,
                "width": h_cfg.width,
                "stages": h_cfg.stages,
                "patch_kernel": h_cfg.patch_kernel,
                "patch_stride": h_cfg.patch_stride,
                "dse": h_cfg.dse,
                "articulatory_head": h_cfg.articulatory_head,
                "intermediate_ctc": h_cfg.intermediate_ctc,
                "blank_calibration": h_cfg.blank_calibration,
            },
            "train_config": h_train.to_json(),
            "vocabulary": vocab.to_json(),
            "standardizer": g_scaler.to_json(),
            "weights": h_model.state_dict(),
            "ema_weights": h_model.state_dict(),
            "step": 1,
        },
        h_ckpt,
    )
    h_res, h_records, posteriors = run_mod.evaluate_hybrid_checkpoint(
        h_ckpt, dataset, ids, ids, device="cpu", keep_log_probs=True
    )
    assert h_res.n_trials == 2
    assert set(posteriors) == set(ids)
    assert posteriors[ids[0]].shape[-1] == N_CLASSES

    # 3. D2 LM decoding
    lm_path = tmp_path / "tiny-lm.json.gz"
    NGramLM(3).fit([["hello"], ["hello", "world"]]).save(lm_path, {"source": "test"})
    overrides_path = tmp_path / "cue-corrections.json"
    overrides_path.write_text(json.dumps({"pronunciations": {}}), encoding="utf-8")
    sentences = {tid: "hello" for tid in ids}
    lm_res, decoded_rows = run_mod.decode_hybrid_lm(
        h_records,
        posteriors,
        sentences,
        lm_path,
        overrides_path,
        run_mod.FROZEN_D2_SETTINGS,
        parameters=h_res.parameters,
        workers=1,
    )
    assert lm_res.is_main is True
    assert lm_res.wer is not None
    assert len(decoded_rows) == 2


def test_build_parser_defaults_and_flags() -> None:
    parser = run_mod.build_parser()
    args = parser.parse_args([])
    assert args.quick is False
    assert args.device == "auto"
    assert args.no_lm is False
    assert args.hybrid_only is False

    args2 = parser.parse_args(["--quick", "--device", "cpu", "--no-lm", "--samples", "3"])
    assert args2.quick is True
    assert args2.device == "cpu"
    assert args2.no_lm is True
    assert args2.samples == 3


REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_PLAN = REPO_ROOT / "experiments" / "tomris-hybrid-2026.json"


def test_torch_import_error_is_actionable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(__import__("sys").modules, "torch", None)
    with pytest.raises(SystemExit, match="training"):
        run_mod._torch()


def test_resolve_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan_dir = tmp_path / "plan-full"
    prepared = tmp_path / "prepared-full"
    monkeypatch.setattr(run_mod, "DEFAULT_PREPARED", prepared)
    assert run_mod.resolve_data_dir(None, plan_dir) is None
    prepared.mkdir()
    assert run_mod.resolve_data_dir(None, plan_dir) == prepared
    plan_dir.mkdir()
    assert run_mod.resolve_data_dir(None, plan_dir) == plan_dir
    explicit = tmp_path / "explicit"
    assert run_mod.resolve_data_dir(explicit, plan_dir) is None
    explicit.mkdir()
    assert run_mod.resolve_data_dir(explicit, plan_dir) == explicit


def test_describe_mode_marks_quick_runs_as_partial() -> None:
    assert run_mod.describe_mode(None) == "Full test split (1,750 trials)"
    quick = run_mod.describe_mode(5, 30)
    assert "30 trials" in quick
    assert "not the official" in quick


def _main_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_mod, "DEFAULT_PLAN", REAL_PLAN)
    monkeypatch.setattr(run_mod, "DEFAULT_PREPARED", tmp_path / "artifacts/voice-source/full")
    return tmp_path


def test_main_reports_missing_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    _main_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(run_mod, "DEFAULT_PLAN", tmp_path / "missing.json")
    assert run_mod.main(["--device", "cpu", "--no-download"]) == 1
    assert "repository root" in capsys.readouterr().err


def test_main_rejects_unfrozen_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _main_workspace(tmp_path, monkeypatch)
    plan = json.loads(REAL_PLAN.read_text(encoding="utf-8"))
    plan["frozen_sha256"] = "0" * 64
    bad = tmp_path / "plan.json"
    bad.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(run_mod, "DEFAULT_PLAN", bad)
    assert run_mod.main(["--device", "cpu", "--no-download"]) == 1
    assert "Refusing" in capsys.readouterr().err


def test_main_missing_data_points_to_prepare_and_data_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _main_workspace(tmp_path, monkeypatch)
    assert run_mod.main(["--device", "cpu", "--no-download"]) == 1
    err = capsys.readouterr().err
    assert "artifacts/voice-source/full" in err
    assert "--data" in err


class _StubVoiceDataset:
    sessions = {"t15.2025.01.01_b0_t0": "t15.2025.01.01", "t15.2025.01.02_b0_t0": "t15.2025.01.02"}

    def __init__(self, root, splits, representation) -> None:
        self.root = root

    def ids(self, split: str | None = None) -> list[str]:
        return list(self.sessions)

    def info(self, trial_id: str) -> SimpleNamespace:
        return SimpleNamespace(session=self.sessions[trial_id])


def _stub_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict]:
    """Workspace with stub data, a stub Hybrid evaluator and a tiny two-trial test split."""
    from paralysis_pipeline import voice

    root = _main_workspace(tmp_path, monkeypatch)
    (root / "artifacts/voice-source/full").mkdir(parents=True)
    checkpoint = root / "hybrid.pt"
    checkpoint.write_bytes(b"stub")
    metadata = root / "trials.csv"
    metadata.write_text(
        "trial_id,sentence\nt15.2025.01.01_b0_t0,hello\nt15.2025.01.02_b0_t0,world\n",
        encoding="utf-8",
    )
    splits = root / "splits.csv"
    splits.write_text(
        "trial_id,split_standard\nt15.2024.12.01_b0_t0,train\n"
        "t15.2025.01.01_b0_t0,test\nt15.2025.01.02_b0_t0,test\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(run_mod, "DEFAULT_HYBRID_CHECKPOINT", checkpoint)
    monkeypatch.setattr(run_mod, "DEFAULT_METADATA", metadata)
    monkeypatch.setattr(run_mod, "DEFAULT_SPLITS", splits)
    monkeypatch.setattr(voice, "VoiceDataset", _StubVoiceDataset)
    calls: dict = {}

    def fake_hybrid(path, dataset, eval_ids, context_ids, device, *, keep_log_probs):
        calls.update(path=path, eval_ids=list(eval_ids), device=device, keep=keep_log_probs)
        records = [
            {
                "trial_id": tid,
                "session": dataset.info(tid).session,
                "reference": [1, 2, 3, 4],
                "errors": 1,
            }
            for tid in eval_ids
        ]
        result = run_mod.ModelResult(
            name="Tomris-Hybrid (A1, D0 greedy)",
            protocol="stub",
            parameters=10,
            n_trials=len(records),
            n_reference=4 * len(records),
            per=0.25,
            success=0.75,
            elapsed_s=0.0,
            device=device,
            is_main=not keep_log_probs,
        )
        return result, records, {}

    monkeypatch.setattr(run_mod, "evaluate_hybrid_checkpoint", fake_hybrid)
    return root, checkpoint, calls


def test_main_end_to_end_with_stubbed_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root, checkpoint, calls = _stub_main(tmp_path, monkeypatch)
    out = root / "report"
    code = run_mod.main(
        ["--device", "cpu", "--no-download", "--no-lm", "--per-day", "1", "--out", str(out)]
    )
    assert code == 0
    assert calls["path"] == checkpoint
    assert calls["keep"] is False
    assert len(calls["eval_ids"]) == 2
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["partial"] is True
    assert "not the official" in summary["mode"]
    assert summary["results"][0]["per"] == 0.25
    assert [day["split"] for day in summary["per_day"]] == ["train", "test", "test"]
    assert (out / "report.html").read_text(encoding="utf-8").startswith("<!doctype html>")
    assert "Data:" in capsys.readouterr().out


def _baseline(tmp_path: Path, body: bytes = b"weights") -> run_mod.BaselineSpec:
    import hashlib

    return run_mod.BaselineSpec(
        name="GRU (width 96)",
        checkpoint=tmp_path / "artifacts/voice-2026-primary/gru-s0-lr0.001/best.pt",
        asset="gru96-s0.pt",
        sha256=hashlib.sha256(body).hexdigest(),
    )


def _fake_gh(body: bytes, calls: list, returncode: int = 0):
    def runner(command, check):
        calls.append(command)
        if returncode == 0:
            directory = Path(command[command.index("--dir") + 1])
            (directory / command[command.index("--pattern") + 1]).write_bytes(body)
        return SimpleNamespace(returncode=returncode)

    return runner


def test_default_baselines_pin_release_assets_matching_the_frozen_ledgers() -> None:
    ledger = json.loads(Path("docs/evidence/voice-2026-audit.json").read_text(encoding="utf-8"))
    frozen = {
        name: digest
        for comparison in ledger["final_comparisons"].values()
        for name, digest in comparison.get("checkpoints", {}).items()
    }
    assets = [spec.asset for spec in run_mod.DEFAULT_BASELINES]
    assert len(set(assets)) == len(assets) == 4
    for spec in run_mod.DEFAULT_BASELINES:
        assert spec.checkpoint.name == "best.pt"
        assert frozen[spec.checkpoint.parent.name] == spec.sha256


def test_baseline_checkpoint_is_downloaded_verified_and_placed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: "gh")
    spec, calls = _baseline(tmp_path), []
    assert run_mod.ensure_baseline_checkpoint(spec, runner=_fake_gh(b"weights", calls)) is None
    assert spec.checkpoint.read_bytes() == b"weights"
    command = calls[0]
    assert command[:4] == ["gh", "release", "download", "models-2026-baselines"]
    assert command[command.index("--pattern") + 1] == "gru96-s0.pt"
    assert sorted(p.name for p in spec.checkpoint.parent.iterdir()) == ["best.pt"]
    # A verified local copy is reused without another download.
    assert run_mod.ensure_baseline_checkpoint(spec, runner=_fake_gh(b"x", calls)) is None
    assert len(calls) == 1


def test_corrupt_local_baseline_is_replaced_only_by_a_verified_download(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: "gh")
    spec, calls = _baseline(tmp_path), []
    spec.checkpoint.parent.mkdir(parents=True)
    spec.checkpoint.write_bytes(b"tampered")
    problem = run_mod.ensure_baseline_checkpoint(spec, download=False)
    assert problem == "local checkpoint SHA-256 mismatch; downloads disabled (--no-download)"
    problem = run_mod.ensure_baseline_checkpoint(spec, runner=_fake_gh(b"wrong", calls))
    assert "failed SHA-256 verification" in problem
    assert spec.checkpoint.read_bytes() == b"tampered"
    assert sorted(p.name for p in spec.checkpoint.parent.iterdir()) == ["best.pt"]
    assert run_mod.ensure_baseline_checkpoint(spec, runner=_fake_gh(b"weights", calls)) is None
    assert spec.checkpoint.read_bytes() == b"weights"


def test_baseline_download_failures_are_reported(tmp_path, monkeypatch) -> None:
    spec = _baseline(tmp_path)
    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: None)
    assert "gh CLI not found" in run_mod.ensure_baseline_checkpoint(spec)
    monkeypatch.setattr(run_mod.shutil, "which", lambda _name: "gh")
    failed = run_mod.ensure_baseline_checkpoint(spec, runner=_fake_gh(b"", [], returncode=1))
    assert (
        failed
        == "checkpoint missing; download of 'gru96-s0.pt' from 'models-2026-baselines' failed"
    )
    unpinned = run_mod.BaselineSpec("Local", tmp_path / "local.pt")
    assert run_mod.ensure_baseline_checkpoint(unpinned) == "checkpoint missing"
    unpinned.checkpoint.write_bytes(b"anything")
    assert run_mod.ensure_baseline_checkpoint(unpinned) is None


def test_main_fetches_and_evaluates_verified_baselines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    root, _, _ = _stub_main(tmp_path, monkeypatch)
    ready = {spec.name for spec in run_mod.DEFAULT_BASELINES[:2]}
    fetched = []

    def fake_ensure(spec, *, download):
        fetched.append((spec.name, download))
        return None if spec.name in ready else "checkpoint missing; download failed"

    def fake_baseline(spec, dataset, eval_ids, device):
        records = [
            {
                "trial_id": tid,
                "session": dataset.info(tid).session,
                "reference": [1, 2],
                "hypothesis": [1],
                "n_reference": 2,
                "errors": 1,
            }
            for tid in eval_ids
        ]
        per = 0.5 if spec.name == "GRU (width 96)" else 0.6
        result = run_mod.ModelResult(
            spec.name, spec.protocol, 5, len(records), 2 * len(records), per, 1 - per, 0.0, device
        )
        return result, records

    monkeypatch.setattr(run_mod, "ensure_baseline_checkpoint", fake_ensure)
    monkeypatch.setattr(run_mod, "evaluate_baseline_checkpoint", fake_baseline)
    out = root / "report"
    assert run_mod.main(["--device", "cpu", "--no-lm", "--out", str(out)]) == 0
    assert [name for name, _ in fetched] == [s.name for s in run_mod.DEFAULT_BASELINES]
    assert all(download for _, download in fetched)
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in summary["results"]][1:] == ["GRU (width 96)", "GRU (width 112)"]
    assert summary["skipped"] == [
        "Tomris-Fusion (checkpoint missing; download failed)",
        "Tomris-Preview (checkpoint missing; download failed)",
    ]
    assert "Skipping Tomris-Fusion" in capsys.readouterr().out
    saved = {name: Path(path) for name, path in summary["predictions"].items()}
    assert saved == {
        "GRU (width 96)": out / "predictions" / "gru-width-96.jsonl",
        "GRU (width 112)": out / "predictions" / "gru-width-112.jsonl",
    }
    rows = [json.loads(line) for line in saved["GRU (width 96)"].read_text().splitlines()]
    assert len(rows) == summary["n_trials"] and all(r["errors"] == 1 for r in rows)


def test_lm_workers_are_capped_by_physical_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    gb = 1_000_000_000
    assert run_mod.memory_safe_workers(8, 8 * gb) == 3
    assert run_mod.memory_safe_workers(12, 14 * gb) == 12
    assert run_mod.memory_safe_workers(8, 64 * gb) == 8
    assert run_mod.memory_safe_workers(4, 2 * gb) == 1
    assert run_mod.memory_safe_workers(0, None) == 1
    assert run_mod.memory_safe_workers(6, None) == 6
    assert run_mod.physical_memory() is None or run_mod.physical_memory() > 0

    def unsupported(name):
        raise ValueError(name)

    monkeypatch.setattr(run_mod.os, "sysconf", unsupported, raising=False)
    monkeypatch.setattr(run_mod.sys, "platform", "linux")
    assert run_mod.physical_memory() is None


def _article(tmp_path: Path, *, bib: bool = True) -> Path:
    article = tmp_path / "article"
    article.mkdir()
    (article / "main.tex").write_text("\\documentclass{article}", encoding="utf-8")
    if bib:
        (article / "references.bib").write_text("", encoding="utf-8")
    return article / "main.tex"


def _which(*available: str):
    return lambda name: f"/tex/{name}" if name in available else None


class _TexRunner:
    """Records commands; writes the PDF on the last one unless told to fail."""

    def __init__(
        self, tex: Path, *, fail_on: str | None = None, code: int = 1, pdf=b"%PDF"
    ) -> None:
        self.tex, self.fail_on, self.code, self.pdf = tex, fail_on, code, pdf
        self.commands: list[list[str]] = []

    def __call__(self, command, **kwargs):
        self.commands.append(list(command))
        if kwargs.get("cwd") is not None:
            assert Path(kwargs["cwd"]) == self.tex.parent
        if self.fail_on and Path(command[0]).name == self.fail_on:
            return SimpleNamespace(
                returncode=self.code,
                stdout="noise\n! Undefined control sequence.\nl.12 \\foo\n",
                stderr="",
            )
        if self.pdf is not None:
            self.tex.with_suffix(".pdf").write_bytes(self.pdf)
        return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_latex_plan_prefers_tectonic_then_latexmk_then_pdflatex_and_xelatex() -> None:
    assert run_mod.latex_plan("main", _which()) is None
    assert run_mod.latex_plan("main", _which("tectonic", "pdflatex", "bibtex")) == (
        "tectonic",
        [["/tex/tectonic", "-X", "compile", "main.tex"]],
    )
    name, commands = run_mod.latex_plan("main", _which("latexmk", "pdflatex", "bibtex"))
    assert name == "latexmk" and commands[0][1:] == [
        "-pdf",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "main.tex",
    ]
    name, commands = run_mod.latex_plan("main", _which("pdflatex", "bibtex"))
    assert name == "pdflatex + bibtex"
    assert [c[0] for c in commands] == [
        "/tex/pdflatex",
        "/tex/bibtex",
        "/tex/pdflatex",
        "/tex/pdflatex",
    ]
    assert run_mod.latex_plan("main", _which("pdflatex")) is None
    name, commands = run_mod.latex_plan("main", _which("xelatex", "bibtex"))
    assert name == "xelatex + bibtex" and commands[0][0] == "/tex/xelatex"


def test_run_latex_builds_without_torch_or_data(tmp_path: Path, monkeypatch, capsys) -> None:
    tex = _article(tmp_path)
    runner = _TexRunner(tex)
    monkeypatch.setattr(run_mod, "_torch", lambda: pytest.fail("run latex must not import torch"))
    monkeypatch.setattr(run_mod.shutil, "which", _which("pdflatex", "bibtex"))
    monkeypatch.setattr(run_mod.subprocess, "run", runner)
    for suffix in (".aux", ".log", ".bbl"):
        tex.with_suffix(suffix).write_text("x", encoding="utf-8")
    out_pdf = tmp_path / "out" / "paper.pdf"
    assert run_mod.main(["latex", "--tex", str(tex), "--out-pdf", str(out_pdf), "--clean"]) == 0
    assert out_pdf.read_bytes() == b"%PDF"
    assert not tex.with_suffix(".aux").exists() and not tex.with_suffix(".log").exists()
    assert len(runner.commands) == 4
    assert f"Built {out_pdf}" in capsys.readouterr().out
    assert (
        run_mod.main(["latex", "--tex", str(tex), "--out-pdf", str(tex.with_suffix(".pdf"))]) == 0
    )
    assert run_mod.main(["--latex", "--tex", str(tex)]) == 0
    assert len(runner.commands) == 12


def test_run_latex_reports_missing_inputs_and_compiler(tmp_path: Path, capsys) -> None:
    assert run_mod.compile_latex(["--tex", str(tmp_path / "none.tex")]) == 1
    assert "repository root" in capsys.readouterr().err
    tex = _article(tmp_path)
    assert run_mod.compile_latex(["--tex", str(tex)], which=_which(), runner=None) == 1
    assert "No LaTeX compiler found" in capsys.readouterr().err


def test_run_latex_surfaces_tex_errors_and_tolerates_bibtex_warnings(
    tmp_path: Path, capsys
) -> None:
    tex = _article(tmp_path)
    which = _which("pdflatex", "bibtex")
    failing = _TexRunner(tex, fail_on="pdflatex", pdf=None)
    assert run_mod.compile_latex(["--tex", str(tex)], which=which, runner=failing) == 1
    err = capsys.readouterr().err
    assert "pdflatex failed (exit 1)" in err and "! Undefined control sequence." in err
    assert "noise" not in err
    warning = _TexRunner(tex, fail_on="bibtex", code=1)
    assert run_mod.compile_latex(["--tex", str(tex)], which=which, runner=warning) == 0
    tex.with_suffix(".pdf").unlink()
    broken = _TexRunner(tex, fail_on="bibtex", code=2)
    assert run_mod.compile_latex(["--tex", str(tex)], which=which, runner=broken) == 1
    empty = _TexRunner(tex, pdf=b"")
    assert run_mod.compile_latex(["--tex", str(tex)], which=_which("tectonic"), runner=empty) == 1
    assert "missing or empty" in capsys.readouterr().err


def test_tex_error_lines_falls_back_to_the_output_tail() -> None:
    assert run_mod.tex_error_lines("a\nb\nc", limit=2) == ["b", "c"]


def test_run_latex_regenerates_figures_first(tmp_path: Path, monkeypatch, capsys) -> None:
    tex = _article(tmp_path)
    monkeypatch.chdir(tmp_path)
    which = _which("tectonic")
    runner = _TexRunner(tex)
    args = ["--tex", str(tex), "--regenerate-figures"]
    assert run_mod.compile_latex(args, which=which, runner=runner) == 1
    assert "--regenerate-figures needs" in capsys.readouterr().err
    (tex.parent / "generate_figures.py").write_text("", encoding="utf-8")
    report = tmp_path / "artifacts" / "report" / "report.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    assert run_mod.compile_latex(args, which=which, runner=runner) == 0
    assert runner.commands[0][1].endswith("generate_figures.py")
    failing = _TexRunner(tex, fail_on=Path(run_mod.sys.executable).name)
    assert run_mod.compile_latex(args, which=which, runner=failing) == 1
    assert "Figure generation failed" in capsys.readouterr().err
