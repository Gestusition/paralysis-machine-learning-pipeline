"""End-to-end CLI tests for the full Tomris-Hybrid pipeline (A1, Track C, LM, decode, rescore)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cmudict
import numpy as np
import pytest

from paralysis_pipeline import (
    decode_eval,
    hybrid_calibrate,
    hybrid_train,
    lm_text,
    rescore,
)
from paralysis_pipeline.data import N_FEATURES, Trial
from paralysis_pipeline.dataset import TrialInfo
from paralysis_pipeline.decode import Lexicon, words_to_phonemes
from paralysis_pipeline.hybrid_train import plan_digest

TINY_MODEL = {
    "width": 32,
    "control_width": 16,
    "day_dim": 8,
    "pca_components": 8,
    "stages": 2,
    "dropout": 0.0,
}

TINY_TRAIN = {
    "steps": 3,
    "warmup": 1,
    "batch_size": 4,
    "eval_every": 3,
    "patience": 2,
    "threads": 1,
    "bank_frames": 6,
    "eval_context": 4,
    "eval_batch_size": 4,
    "context_sizes": [0, 2],
    "augment": {"white_noise": 0.05, "max_mask_s": 0.1},
}

TRAIN_SENTENCES = [
    "how good are you",
    "tell my nurse hello",
    "i clean it",
    "how are you",
]
VAL_SENTENCES = [
    "tell my nurse",
    "how good are you",
]
TEST_SENTENCES = [
    "i clean it",
    "how are you",
]


class SyntheticVoiceDataset:
    """In-memory stand-in matching VoiceDataset with realistic CMUdict phoneme targets."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        all_words = {
            w for s in (*TRAIN_SENTENCES, *VAL_SENTENCES, *TEST_SENTENCES) for w in s.split()
        }
        lexicon = Lexicon.build(all_words, cmudict.dict())
        self.trials: dict[str, Trial] = {}
        self.split: dict[str, str] = {}
        self.sentences: dict[str, str] = {}
        spec = [
            ("t15.2023.08.11", "train", TRAIN_SENTENCES, 4),
            ("t15.2023.09.01", "train", TRAIN_SENTENCES, 4),
            ("t15.2023.10.01", "val", VAL_SENTENCES, 5),
            ("t15.2023.11.01", "test", TEST_SENTENCES, 5),
        ]
        for day, (session, split_name, pool, count) in enumerate(spec):
            offset = rng.normal(0, 0.3, N_FEATURES).astype(np.float32)
            for idx in range(count):
                sentence = pool[idx % len(pool)]
                phones = np.array(
                    words_to_phonemes(sentence.split(), lexicon.pronunciations),
                    dtype=np.uint8,
                )
                frames = 8 * len(phones) + 4
                features = rng.normal(0, 1, (frames, N_FEATURES)).astype(np.float32) + offset
                for pos, label in enumerate(phones):
                    features[8 * pos : 8 * pos + 8, int(label)] += 3.0 + 0.1 * day
                trial = Trial(session, 0, idx, "unassigned", features, 20, phones, sentence)
                self.trials[trial.trial_id] = trial
                self.split[trial.trial_id] = split_name
                self.sentences[trial.trial_id] = sentence

    def ids(self, split: str | None = None) -> list[str]:
        return [t for t in self.trials if split is None or self.split[t] == split]

    def info(self, tid: str) -> TrialInfo:
        t = self.trials[tid]
        return TrialInfo(tid, t.session, t.block, t.trial, "unassigned", Path("x"), 0, True)

    def load(self, tid: str) -> Trial:
        return self.trials[tid]

    def sessions(self, ids) -> list[str]:
        return sorted({self.trials[t].session for t in ids})

    def iter_trials(self, ids):
        for tid in ids:
            yield self.trials[tid]


def _setup_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    dataset = SyntheticVoiceDataset(seed=0)
    monkeypatch.setattr(hybrid_train, "_open_dataset", lambda plan, data=None: dataset)

    metadata = tmp_path / "trials.csv"
    with metadata.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["trial_id", "sentence"])
        writer.writeheader()
        for tid, sentence in dataset.sentences.items():
            writer.writerow({"trial_id": tid, "sentence": sentence})

    splits = tmp_path / "splits.csv"
    with splits.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["trial_id", "split_standard"])
        writer.writeheader()
        for tid, split_name in dataset.split.items():
            writer.writerow({"trial_id": tid, "split_standard": split_name})

    overrides = tmp_path / "cue-corrections.json"
    overrides.write_text(json.dumps({"pronunciations": {}}), encoding="utf-8")

    extra_text = tmp_path / "extra.txt"
    extra_text.write_text(
        "how good are you\ntell my nurse\nhow are you doing today\n",
        encoding="utf-8",
    )

    plan_path = tmp_path / "plan.json"
    plan = {
        "name": "e2e-hybrid",
        "data": str(tmp_path / "full"),
        "splits": str(splits),
        "representation": "voice2026-float20",
        "frozen_sha256": None,
        "runs": [
            {
                "name": "base-hybrid",
                "model": TINY_MODEL,
                "training": TINY_TRAIN,
            }
        ],
    }
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    lm_path = tmp_path / "lm.json.gz"
    lm_text.main(
        [
            "build",
            "--text",
            str(extra_text),
            "--out",
            str(lm_path),
            "--order",
            "2",
            "--min-count",
            "1",
            "--metadata",
            str(metadata),
            "--splits",
            str(splits),
            "--overrides",
            str(overrides),
        ]
    )
    assert lm_path.exists()

    return {
        "plan": plan_path,
        "metadata": metadata,
        "splits": splits,
        "overrides": overrides,
        "lm": lm_path,
    }


def _freeze_plan(plan_path: Path) -> None:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["frozen_sha256"] = plan_digest(plan)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")


class _FakeLLMScorer:
    def __init__(self, name: str, device: str = "cpu", dtype: str = "float32") -> None:
        self.name = name

    def __call__(self, texts):
        return [-float(len(t)) for t in texts]


def test_hybrid_a1_end_to_end_cli_chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Train -> eval (val) -> decode_eval (val) -> freeze guard -> eval/decode/rescore (test)."""
    ws = _setup_workspace(tmp_path, monkeypatch)
    monkeypatch.setattr(rescore, "LLMScorer", _FakeLLMScorer)

    # 1. Train via CLI
    runs_dir = tmp_path / "runs"
    hybrid_train.main(
        [
            "train",
            "--plan",
            str(ws["plan"]),
            "--run",
            "base-hybrid",
            "--out",
            str(runs_dir),
            "--device",
            "cpu",
        ]
    )
    checkpoint = runs_dir / "base-hybrid" / "best.pt"
    assert checkpoint.exists()

    # 2. Evaluate on validation (Track A1)
    val_eval = tmp_path / "eval-val-A1"
    hybrid_train.main(
        [
            "evaluate",
            "--plan",
            str(ws["plan"]),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--track",
            "A1",
            "--out",
            str(val_eval),
        ]
    )
    assert (val_eval / "predictions.jsonl").exists()
    assert (val_eval / "log_probs.npz").exists()

    # 3. Tune decoder on validation
    val_decode = tmp_path / "decode-val-A1"
    decode_eval.main(
        [
            "--runs",
            str(val_eval),
            "--split",
            "val",
            "--out",
            str(val_decode),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--lm-model",
            str(ws["lm"]),
            "--workers",
            "1",
            "--blank-penalty",
            "0.0",
            "0.5",
            "--lm-weight",
            "0.5",
            "--word-bonus",
            "0.0",
        ]
    )
    val_metrics = json.loads((val_decode / "metrics.json").read_text(encoding="utf-8"))
    assert val_metrics["split"] == "val" and val_metrics["track"] == "A1"

    # 4. Frozen plan guard rejects unfrozen and tampered plans on test split
    test_eval = tmp_path / "eval-test-A1"
    with pytest.raises(SystemExit, match="freeze"):
        hybrid_train.main(
            [
                "evaluate",
                "--plan",
                str(ws["plan"]),
                "--checkpoint",
                str(checkpoint),
                "--split",
                "test",
                "--track",
                "A1",
                "--out",
                str(test_eval),
            ]
        )
    tampered = json.loads(ws["plan"].read_text(encoding="utf-8"))
    tampered["frozen_sha256"] = "0" * 64
    ws["plan"].write_text(json.dumps(tampered, indent=2), encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match"):
        hybrid_train.main(
            [
                "evaluate",
                "--plan",
                str(ws["plan"]),
                "--checkpoint",
                str(checkpoint),
                "--split",
                "test",
                "--track",
                "A1",
                "--out",
                str(test_eval),
            ]
        )

    # 5. Freeze plan properly and run single frozen test evaluation + decoding
    _freeze_plan(ws["plan"])
    hybrid_train.main(
        [
            "evaluate",
            "--plan",
            str(ws["plan"]),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
            "--track",
            "A1",
            "--out",
            str(test_eval),
        ]
    )
    test_decode = tmp_path / "decode-test-A1"
    decode_eval.main(
        [
            "--runs",
            str(test_eval),
            "--split",
            "test",
            "--out",
            str(test_decode),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--lm-model",
            str(ws["lm"]),
            "--settings-from",
            str(val_decode / "metrics.json"),
            "--plan",
            str(ws["plan"]),
            "--workers",
            "1",
        ]
    )
    test_metrics = json.loads((test_decode / "metrics.json").read_text(encoding="utf-8"))
    assert test_metrics["split"] == "test"
    assert test_metrics["track"] == "A1"
    assert test_metrics["settings"] == val_metrics["settings"]
    assert test_metrics["success"] == pytest.approx(1 - test_metrics["system_per"])

    # 6. End-to-end D3 n-best + LLM rescoring CLI chain (val tune -> test frozen)
    val_nbest = tmp_path / "nbest-val"
    rescore.main(
        [
            "nbest",
            "--runs",
            str(val_eval),
            "--lm-model",
            str(ws["lm"]),
            "--decode-settings",
            str(val_decode / "metrics.json"),
            "--split",
            "val",
            "--out",
            str(val_nbest),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--n",
            "4",
            "--beam",
            "8",
            "--workers",
            "1",
        ]
    )
    val_rescore = tmp_path / "rescore-val"
    rescore.main(
        [
            "score",
            "--nbest",
            str(val_nbest),
            "--split",
            "val",
            "--out",
            str(val_rescore),
            "--formats",
            "plain",
            "--lm-weight",
            "0.5",
            "--word-bonus",
            "0.0",
            "--llm-weight",
            "0.0",
            "0.25",
        ]
    )
    test_nbest = tmp_path / "nbest-test"
    rescore.main(
        [
            "nbest",
            "--runs",
            str(test_eval),
            "--lm-model",
            str(ws["lm"]),
            "--decode-settings",
            str(val_decode / "metrics.json"),
            "--split",
            "test",
            "--out",
            str(test_nbest),
            "--plan",
            str(ws["plan"]),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--n",
            "4",
            "--beam",
            "8",
            "--workers",
            "1",
        ]
    )
    test_rescore = tmp_path / "rescore-test"
    rescore.main(
        [
            "score",
            "--nbest",
            str(test_nbest),
            "--split",
            "test",
            "--out",
            str(test_rescore),
            "--plan",
            str(ws["plan"]),
            "--settings-from",
            str(val_rescore / "metrics.json"),
        ]
    )
    rescore_metrics = json.loads((test_rescore / "metrics.json").read_text(encoding="utf-8"))
    assert rescore_metrics["split"] == "test"
    assert rescore_metrics["track"] == "A1"

    # 7. rescore CLI guards: fresh outputs, matching splits, validation-only settings
    nbest_common = [
        "--lm-model", str(ws["lm"]), "--plan", str(ws["plan"]),
        "--metadata", str(ws["metadata"]), "--splits", str(ws["splits"]),
        "--overrides", str(ws["overrides"]), "--n", "4", "--beam", "8", "--workers", "1",
    ]  # fmt: skip
    val_settings = ["--decode-settings", str(val_decode / "metrics.json")]
    guards = [
        (["nbest", "--runs", str(val_eval), "--split", "val", "--out", str(val_nbest),
          *val_settings], "already exists"),
        (["nbest", "--runs", str(val_eval), "--split", "test", "--out", str(tmp_path / "g1"),
          *val_settings], "test trials only"),
        (["nbest", "--runs", str(val_eval), "--split", "val", "--out", str(tmp_path / "g2"),
          "--decode-settings", str(test_decode / "metrics.json")], "validation decode_eval"),
    ]  # fmt: skip
    for argv, message in guards:
        with pytest.raises(SystemExit, match=message):
            rescore.main(argv + nbest_common)
    score_guards = [
        (["--nbest", str(val_nbest), "--split", "test"], "n-best split differs"),
        (["--nbest", str(test_nbest), "--split", "test"], "needs --settings-from"),
        (["--nbest", str(test_nbest), "--split", "test",
          "--settings-from", str(test_rescore / "metrics.json")], "must be a validation"),
    ]  # fmt: skip
    for argv, message in score_guards:
        with pytest.raises(SystemExit, match=message):
            rescore.main(["score", *argv, "--out", str(tmp_path / "g3"), "--plan", str(ws["plan"])])


def test_hybrid_track_c_calibration_to_decode_eval_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Track C calibration CLI -> decode_eval CLI on val and frozen test splits."""
    ws = _setup_workspace(tmp_path, monkeypatch)

    runs_dir = tmp_path / "runs"
    hybrid_train.main(
        [
            "train",
            "--plan",
            str(ws["plan"]),
            "--run",
            "base-hybrid",
            "--out",
            str(runs_dir),
            "--device",
            "cpu",
        ]
    )
    checkpoint = runs_dir / "base-hybrid" / "best.pt"

    calib_val = tmp_path / "calib-val"
    hybrid_calibrate.main(
        [
            "--plan",
            str(ws["plan"]),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "val",
            "--out",
            str(calib_val),
            "--shots",
            "2",
            "--steps",
            "0",
            "2",
            "--batch-size",
            "2",
        ]
    )
    assert (calib_val / "steps-2" / "predictions.jsonl").exists()
    with pytest.raises(SystemExit, match="already exists"):
        hybrid_calibrate.main(
            ["--plan", str(ws["plan"]), "--checkpoint", str(checkpoint), "--out", str(calib_val)]
        )

    val_decode = tmp_path / "decode-calib-val"
    decode_eval.main(
        [
            "--runs",
            str(calib_val / "steps-2"),
            "--split",
            "val",
            "--out",
            str(val_decode),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--lm-model",
            str(ws["lm"]),
            "--workers",
            "1",
            "--blank-penalty",
            "0.0",
            "--lm-weight",
            "0.5",
            "--word-bonus",
            "0.0",
        ]
    )
    val_metrics = json.loads((val_decode / "metrics.json").read_text(encoding="utf-8"))
    assert val_metrics["track"] == "C" and val_metrics["n_trials"] == 3

    # Unfrozen plan blocks test Track C calibration
    calib_test = tmp_path / "calib-test"
    with pytest.raises(SystemExit, match="freeze"):
        hybrid_calibrate.main(
            [
                "--plan",
                str(ws["plan"]),
                "--checkpoint",
                str(checkpoint),
                "--split",
                "test",
                "--out",
                str(calib_test),
                "--shots",
                "2",
                "--steps",
                "2",
                "--batch-size",
                "2",
            ]
        )

    _freeze_plan(ws["plan"])
    hybrid_calibrate.main(
        [
            "--plan",
            str(ws["plan"]),
            "--checkpoint",
            str(checkpoint),
            "--split",
            "test",
            "--out",
            str(calib_test),
            "--shots",
            "2",
            "--steps",
            "2",
            "--batch-size",
            "2",
        ]
    )
    test_decode = tmp_path / "decode-calib-test"
    decode_eval.main(
        [
            "--runs",
            str(calib_test / "steps-2"),
            "--split",
            "test",
            "--out",
            str(test_decode),
            "--metadata",
            str(ws["metadata"]),
            "--splits",
            str(ws["splits"]),
            "--overrides",
            str(ws["overrides"]),
            "--lm-model",
            str(ws["lm"]),
            "--settings-from",
            str(val_decode / "metrics.json"),
            "--plan",
            str(ws["plan"]),
            "--workers",
            "1",
        ]
    )
    test_metrics = json.loads((test_decode / "metrics.json").read_text(encoding="utf-8"))
    assert test_metrics["split"] == "test"
    assert test_metrics["track"] == "C"
    assert test_metrics["n_trials"] == 3
