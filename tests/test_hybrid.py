"""Tomris-Hybrid model, trainer and evaluation tracks on tiny synthetic days."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from paralysis_pipeline import articulatory
from paralysis_pipeline.augment import NO_AUGMENTATION, AugmentConfig
from paralysis_pipeline.data import N_FEATURES, Trial
from paralysis_pipeline.dataset import TrialInfo
from paralysis_pipeline.hybrid import (
    HybridConfig,
    HybridDecoder,
    output_lengths,
    parameter_count,
    trial_summary,
)
from paralysis_pipeline.hybrid_calibrate import (
    CalibrationConfig,
    adapted_parameters,
    calibrate,
    calibration_split,
)
from paralysis_pipeline.hybrid_train import (
    EMA,
    ContextBank,
    HybridTrainConfig,
    collate,
    config_from_json,
    evaluate_hybrid,
    hybrid_loss,
    info_nce,
    learning_rate,
    load_hybrid,
    load_plan,
    masked_ctc,
    recency_weights,
    seed_everything,
    train_hybrid,
    training_batch,
    verify_frozen_plan,
)
from paralysis_pipeline.preprocessing import GlobalStandardizer, SessionVocabulary

TINY = dict(width=32, control_width=16, day_dim=8, pca_components=8, stages=2, dropout=0.0)


class FakeDataset:
    """In-memory stand-in exposing the VoiceDataset access methods used by training."""

    def __init__(self, sessions: dict[str, str], per_day: int = 6, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.trials: dict[str, Trial] = {}
        self.split: dict[str, str] = {}
        for day, (session, split) in enumerate(sessions.items()):
            offset = rng.normal(0, 0.5, N_FEATURES).astype(np.float32)
            for index in range(per_day):
                labels = rng.integers(1, 41, size=int(rng.integers(3, 6))).astype(np.uint8)
                frames = 8 * len(labels) + int(rng.integers(0, 8))
                features = rng.normal(0, 1, (frames, N_FEATURES)).astype(np.float32) + offset
                for position, label in enumerate(labels):
                    features[8 * position : 8 * position + 8, label] += 3 + day * 0.1
                trial = Trial(session, 0, index, "unassigned", features, 20, labels, "x")
                self.trials[trial.trial_id] = trial
                self.split[trial.trial_id] = split

    def ids(self, split: str | None = None) -> list[str]:
        return [t for t in self.trials if split is None or self.split[t] == split]

    def info(self, tid: str) -> TrialInfo:
        t = self.trials[tid]
        return TrialInfo(tid, t.session, 0, t.trial, "unassigned", Path("x"), 0, True)

    def load(self, tid: str) -> Trial:
        return self.trials[tid]

    def sessions(self, ids) -> list[str]:
        return sorted({self.trials[t].session for t in ids})

    def iter_trials(self, ids):
        for tid in ids:
            yield self.trials[tid]


@pytest.fixture
def days() -> FakeDataset:
    return FakeDataset(
        {
            "t15.2023.08.11": "train",
            "t15.2023.08.13": "train",
            "t15.2023.09.01": "train",
            "t15.2023.10.01": "val",
        }
    )


@pytest.fixture(autouse=True)
def seeded():
    seed_everything(HybridTrainConfig(threads=1))


def small_train(**overrides) -> HybridTrainConfig:
    values = dict(
        steps=4,
        warmup=1,
        batch_size=4,
        eval_every=2,
        patience=3,
        threads=1,
        bank_frames=6,
        eval_context=4,
        eval_batch_size=5,
        context_sizes=(0, 2, 4),
        augment=AugmentConfig(white_noise=0.1, max_mask_s=0.1),
    )
    return HybridTrainConfig(**(values | overrides))


def test_full_hybrid_shapes_parameters_and_causality():
    model = HybridDecoder(HybridConfig(), 3)
    assert 5_200_000 < parameter_count(model) < 5_400_000
    model = HybridDecoder(HybridConfig(**TINY), 2).eval()
    x = torch.randn(2, 37, N_FEATURES)
    lengths = torch.tensor([30, 37])
    context = torch.randn(2, 3, 5, N_FEATURES)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    out = model(x, lengths, context, mask)
    assert out["logits"].shape == (2, 10, 41)
    assert out["lengths"].tolist() == [8, 10]
    assert out["gates"].shape == (2, 10, 8)
    torch.testing.assert_close(out["gates"].sum(-1), torch.full((2, 10), 8.0))
    assert set(out) >= {"inter_logits", "tier_manner", "tier_place", "tier_voicing"}
    # Changing 20 ms frames from 32 onward can only change 80 ms frames from 8 onward.
    changed = x.clone()
    changed[1, 32:] = 1e3
    changed[0, 30:] = 1e3  # padding of trial 0
    other = model(changed, lengths, context, mask)
    torch.testing.assert_close(out["logits"][1, :8], other["logits"][1, :8])
    torch.testing.assert_close(out["logits"][0, :8], other["logits"][0, :8])
    assert not torch.allclose(out["logits"][1, 8:], other["logits"][1, 8:])
    single = model(x[:1, :30], lengths[:1], context[:1, :2], mask[:1, :2])
    torch.testing.assert_close(single["logits"], out["logits"][:1, :8], rtol=1e-4, atol=1e-5)
    # Trials without context use the learned prior; padding contexts cannot leak.
    padded = context.clone()
    padded[0, 2] = 1e3
    padded[1] = 1e3
    torch.testing.assert_close(model(x, lengths, padded, mask)["logits"], out["logits"])
    assert torch.equal(out["day_state"][1], model.day_encoder.prior)


@pytest.mark.parametrize(
    "overrides",
    [
        {"backbone": "gru"},
        {"dse": "lookup"},
        {"dse": "none", "blank_calibration": False},
        {"router": "frame"},
        {"router": "off"},
        {"scale_mixing": "mean"},
        {"scale_mixing": "single"},
        {"remap_rank": 0},
        {"articulatory_head": False, "intermediate_ctc": False},
        {"patch_kernel": 4, "patch_stride": 1},
    ],
)
def test_ablations_run_and_backpropagate(overrides):
    config = HybridConfig(**(TINY | overrides))
    model = HybridDecoder(config, 2).train()
    x = torch.randn(3, 24, N_FEATURES)
    lengths = torch.tensor([24, 20, 9])
    out = model(x, lengths, None, None, torch.tensor([0, 1, 2]))
    assert out["logits"].shape[1] == -(-24 // config.patch_stride)
    out["logits"].logsumexp(-1).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    if config.scale_mixing == "single" and config.backbone == "mgsm":
        assert out["scale_weights_0"].shape[-1] == 1


def test_lookup_requires_sessions_and_valid_indices():
    model = HybridDecoder(HybridConfig(**TINY, dse="lookup"), 2)
    x, lengths = torch.randn(1, 8, N_FEATURES), torch.tensor([8])
    with pytest.raises(ValueError, match="session index"):
        model(x, lengths)
    with pytest.raises(ValueError, match="outside"):
        model(x, lengths, sessions=torch.tensor([3]))


def test_input_validation_and_config_errors():
    model = HybridDecoder(HybridConfig(**TINY), 1)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(1, 4, 10), torch.tensor([4]))
    with pytest.raises(ValueError, match="one entry"):
        model(torch.randn(1, 4, N_FEATURES), torch.tensor([4, 4]))
    with pytest.raises(ValueError, match="outside"):
        model(torch.randn(1, 4, N_FEATURES), torch.tensor([5]))
    with pytest.raises(ValueError, match="context_mask"):
        model(torch.randn(1, 4, N_FEATURES), torch.tensor([4]), torch.randn(1, 2, 3, N_FEATURES))
    with pytest.raises(ValueError, match="PCA"):
        model.day_encoder.set_pca(torch.zeros(3), torch.zeros(3, 3))
    with pytest.raises(ValueError, match="n_sessions"):
        HybridDecoder(HybridConfig(**TINY), 0)
    for bad in (
        {"backbone": "x"},
        {"dse": "x"},
        {"router": "x"},
        {"scale_mixing": "x"},
        {"width": 12},
        {"stages": 0},
        {"pca_components": 600},
        {"remap_rank": -1},
        {"patch_kernel": 2, "patch_stride": 4},
        {"dilations": ()},
        {"dropout": 1.0},
    ):
        with pytest.raises(ValueError):
            HybridConfig(**bad)
    assert HybridConfig(backbone="gru").display_name.startswith("GRU")
    assert output_lengths(torch.tensor([1, 4, 5]), 4).tolist() == [1, 1, 2]


def test_group_dropout_keeps_at_least_one_group():
    model = HybridDecoder(HybridConfig(**TINY, group_dropout=0.99), 1).train()
    x = torch.ones(4, 8, N_FEATURES)
    dropped = model._group_dropout(x)
    assert (dropped.unflatten(-1, (8, 64)).abs().sum((1, 3)) > 0).any(-1).all()


def test_trial_summary_is_label_free_statistics():
    frames = torch.randn(2, 5, N_FEATURES)
    summary = trial_summary(frames, torch.zeros(N_FEATURES), torch.eye(N_FEATURES)[:, :3])
    assert summary.shape == (2, 2 * N_FEATURES + 3)
    torch.testing.assert_close(summary[:, :N_FEATURES], frames.mean(1))


def test_global_standardizer_treats_every_day_the_same(days):
    scaler = GlobalStandardizer().fit(days.iter_trials(days.ids("train")))
    first = days.load(days.ids("train")[0])
    other = replace(first, session="t15.2023.10.01")
    np.testing.assert_array_equal(
        scaler.transform_trial(first).features, scaler.transform_trial(other).features
    )
    restored = GlobalStandardizer.from_json(scaler.to_json())
    np.testing.assert_array_equal(
        restored.transform_trial(first).features, scaler.transform_trial(first).features
    )
    with pytest.raises(ValueError, match="global"):
        GlobalStandardizer.from_json(json.dumps({"mode": "session"}))
    with pytest.raises(RuntimeError):
        GlobalStandardizer().transform_trial(first)


def test_context_bank_is_causal_and_label_free(days):
    scaler = GlobalStandardizer().fit(days.iter_trials(days.ids("train")))
    ids = days.ids()
    bank = ContextBank(days, ids, scaler, 4, keep=set(days.ids("train")))
    val = days.ids("val")
    assert bank.previous(val[3], 2) == val[1:3]
    assert bank.previous(val[0], 5) == []
    assert bank.previous(val[3], 0) == []
    assert set(bank.others(val[0], {val[1]})) == set(val[2:])
    assert all(v.shape == (4, N_FEATURES) and v.dtype == np.float16 for v in bank.bank.values())
    assert set(bank.trials) == set(days.ids("train"))
    np.testing.assert_allclose(
        bank.trial(days, scaler, val[0]).features,
        scaler.transform_trial(days.load(val[0])).features,
    )
    mean, basis = bank.pca(days.ids("train"), 3)
    assert mean.shape == (N_FEATURES,) and basis.shape == (N_FEATURES, 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-4)


def test_recency_weights_favor_recent_days(days):
    ids = days.ids("train")
    weights = recency_weights(days, ids, 0.5, 60)
    assert weights.sum() == pytest.approx(1)
    assert weights[-1] > weights[0]
    uniform = recency_weights(days, ids, 0.0, 60)
    np.testing.assert_allclose(uniform, 1 / len(ids))


def test_training_batch_is_deterministic_and_context_is_earlier(days):
    scaler = GlobalStandardizer().fit(days.iter_trials(days.ids("train")))
    train = days.ids("train")
    bank = ContextBank(days, train, scaler, 4)
    vocab = SessionVocabulary.from_sessions(days.sessions(train), unseen="dedicated")
    weights = recency_weights(days, train, 0.5, 60)
    config = small_train(context_sizes=(4,))
    model_config = HybridConfig(**TINY)
    first = training_batch(days, bank, scaler, vocab, train, weights, config, model_config, 7)
    again = training_batch(days, bank, scaler, vocab, train, weights, config, model_config, 7)
    other = training_batch(days, bank, scaler, vocab, train, weights, config, model_config, 8)
    assert torch.equal(first.features, again.features)
    assert torch.equal(first.context, again.context)
    assert not torch.equal(first.features, other.features)
    assert first.alt_context is not None and first.context_mask is not None
    assert first.context_mask.sum(-1).max() <= 4


def test_losses_include_auxiliary_terms(days):
    scaler = GlobalStandardizer().fit(days.iter_trials(days.ids("train")))
    train = days.ids("train")
    bank = ContextBank(days, train, scaler, 4)
    vocab = SessionVocabulary.from_sessions(days.sessions(train), unseen="dedicated")
    config = small_train(context_sizes=(2,), batch_size=6)
    model = HybridDecoder(HybridConfig(**TINY), len(vocab.sessions)).train()
    batch = training_batch(
        days, bank, scaler, vocab, train, np.full(len(train), 1 / len(train)), config,
        model.config, 1,
    )  # fmt: skip
    loss, parts = hybrid_loss(model, batch, config)
    assert set(parts) == {"ctc", "inter", "tier", "day"}
    loss.backward()
    assert torch.isfinite(loss)
    plain = HybridDecoder(
        HybridConfig(**TINY, articulatory_head=False, intermediate_ctc=False, dse="none"), 1
    )
    _, parts = hybrid_loss(plain, batch, config)
    assert set(parts) == {"ctc"}


def test_masked_ctc_skips_infeasible_and_info_nce_edge_cases():
    logits = torch.randn(2, 3, 5, requires_grad=True)
    labels = torch.tensor([[1, 1, 1], [1, 2, 0]])
    loss = masked_ctc(logits, labels, torch.tensor([3, 3]), torch.tensor([3, 2]))
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[0], torch.zeros_like(logits.grad[0]))
    zero = masked_ctc(logits[:1], labels[:1], torch.tensor([3]), torch.tensor([3]))
    assert float(zero.detach()) == 0
    a = torch.randn(3, 4)
    assert float(info_nce(a, a, torch.tensor([True, False, False]), 0.1)) == 0
    aligned = info_nce(a, a, torch.ones(3, dtype=torch.bool), 0.01)
    shuffled = info_nce(a, a[[1, 2, 0]], torch.ones(3, dtype=torch.bool), 0.01)
    assert aligned < shuffled


def test_tier_labels_and_feature_matrix_are_frozen():
    matrix = articulatory.feature_matrix()
    assert matrix.shape == (41, articulatory.N_ARTICULATORY)
    assert (matrix.sum(1) > 0).all()
    assert len({tuple(row) for row in matrix}) >= 37  # IH/IY-like pairs may coincide
    assert len(articulatory.TABLE_SHA256) == 64
    labels = articulatory.tier_labels("voicing", [7, 27, 40])  # B, P, |
    assert labels.tolist() == [2, 1, 3]
    assert articulatory.tier_class("place", 1) == articulatory.TIERS["place"].index("vowel")
    assert articulatory.tier_class("manner", 22) == articulatory.TIERS["manner"].index("nasal")
    with pytest.raises(ValueError):
        articulatory.tier_class("place", 0)
    with pytest.raises(KeyError):
        articulatory.phoneme_features("QQ")
    projection = articulatory.tier_projection("voicing")
    assert projection[1, articulatory.FEATURES.index("voiced")] == -1


def test_train_config_validation_and_schedule():
    config = small_train(steps=10, warmup=2)
    assert learning_rate(config, 1) == pytest.approx(config.learning_rate / 2)
    assert learning_rate(config, 2) == pytest.approx(config.learning_rate)
    assert learning_rate(config, 10) == pytest.approx(config.learning_rate * config.min_lr_ratio)
    restored = config_from_json(HybridTrainConfig, json.loads(json.dumps(config.to_json())))
    assert restored == config
    with pytest.raises(ValueError, match="unknown"):
        config_from_json(HybridTrainConfig, {"epochs": 3})
    for bad in (
        {"steps": 0},
        {"context_sizes": ()},
        {"learning_rate": 0},
        {"tier_weight": -1},
        {"ema_decay": 1},
        {"min_lr_ratio": 0},
        {"device": "tpu"},
        {"seed": -1},
    ):
        with pytest.raises(ValueError):
            small_train(**bad)
    for bad in (
        {"white_noise": -1},
        {"time_masks": -1},
        {"speed_min": 1.2},
        {"dead_channel": 2},
    ):
        with pytest.raises(ValueError):
            AugmentConfig(**bad)


def test_ema_tracks_parameters():
    model = torch.nn.Linear(2, 2)
    ema = EMA(model, 0.5)
    before = ema.shadow["weight"].clone()
    with torch.no_grad():
        model.weight.add_(2)
    ema.update(model)
    torch.testing.assert_close(ema.shadow["weight"], before + 1)


def test_train_select_resume_and_evaluate(days, tmp_path):
    train, val = days.ids("train"), days.ids("val")
    model_config = HybridConfig(**TINY)
    config = small_train()
    summary = train_hybrid(
        days, train, val, tmp_path / "run", model_config, config, {"p": 1}, log=lambda _: None
    )
    assert summary["steps_run"] == 4 and summary["val_per"] is not None
    history = json.loads((tmp_path / "run/history.json").read_text())
    assert [row["step"] for row in history] == [2, 4]
    model, vocab, scaler, payload = load_hybrid(tmp_path / "run/best.pt")
    assert payload["val_metrics"]["per"] == summary["val_per"]
    # Interrupted after the step-2 commit, resumed to the end: bitwise identical weights.
    lines = []

    def interrupt(line):
        lines.append(line)
        if len(lines) == 2:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        train_hybrid(
            days, train, val, tmp_path / "resumed", model_config, config, {"p": 1}, log=interrupt
        )
    assert torch.load(tmp_path / "resumed/last.pt", weights_only=True)["step"] == 2
    train_hybrid(
        days, train, val, tmp_path / "resumed", model_config, config, {"p": 1}, resume=True,
        log=lambda _: None,
    )  # fmt: skip
    state = torch.load(tmp_path / "resumed/last.pt", weights_only=True)
    first = torch.load(tmp_path / "run/last.pt", weights_only=True)
    for key in ("weights", "ema_weights"):
        assert all(torch.equal(first[key][k], v) for k, v in state[key].items())
    with pytest.raises(ValueError, match="differs"):
        train_hybrid(
            days, train, val, tmp_path / "run", model_config, small_train(steps=6), {"p": 2},
            resume=True,
        )  # fmt: skip
    longer = train_hybrid(
        days, train, val, tmp_path / "run", model_config, config, {"p": 1}, resume=True,
        log=lambda _: None,
    )  # fmt: skip
    assert longer["steps_run"] == 4
    bank = ContextBank(days, val, scaler, config.bank_frames, keep=set())
    a0, records, posteriors = evaluate_hybrid(
        model, days, val, bank, scaler, vocab, track="A0", keep_log_probs=True
    )
    a1, _, _ = evaluate_hybrid(model, days, val, bank, scaler, vocab, track="A1")
    assert a0["n_trials"] == a1["n_trials"] == len(val)
    assert records[0]["track"] == "A0"
    assert set(posteriors) == set(val)
    assert all(np.isfinite(p).all() for p in posteriors.values())
    with pytest.raises(ValueError, match="track"):
        evaluate_hybrid(model, days, val, bank, scaler, vocab, track="B")


def test_fixed_budget_training_without_validation(days, tmp_path):
    train = days.ids("train") + days.ids("val")
    summary = train_hybrid(
        days, train, [], tmp_path / "fixed", HybridConfig(**TINY, backbone="gru"),
        small_train(steps=3, eval_every=2, augment=NO_AUGMENTATION), {}, log=lambda _: None,
    )  # fmt: skip
    assert summary["val_per"] is None and summary["best_step"] == 3


def test_progress_lines_do_not_change_training(days, tmp_path):
    train, val = days.ids("train"), days.ids("val")
    lines = []
    config = small_train(steps=3, eval_every=3)
    train_hybrid(
        days, train, val, tmp_path / "p", HybridConfig(**TINY), config, {}, log=lines.append,
        progress_every=1,
    )  # fmt: skip
    progress = [json.loads(line) for line in lines if "progress_step" in line]
    assert [row["progress_step"] for row in progress] == [1, 2]
    assert all(row["s_per_step"] >= 0 and row["eta_hours"] >= 0 for row in progress)
    train_hybrid(
        days, train, val, tmp_path / "q", HybridConfig(**TINY), config, {}, log=lambda _: None,
        progress_every=0,
    )  # fmt: skip
    first = torch.load(tmp_path / "p/last.pt", weights_only=True)["weights"]
    second = torch.load(tmp_path / "q/last.pt", weights_only=True)["weights"]
    assert all(torch.equal(first[k], v) for k, v in second.items())


def test_training_input_errors(days, tmp_path):
    train, val = days.ids("train"), days.ids("val")
    config = small_train()
    with pytest.raises(ValueError, match="disjoint"):
        train_hybrid(days, train, train[:1], tmp_path / "a", HybridConfig(**TINY), config, {})
    with pytest.raises(ValueError, match="duplicate"):
        train_hybrid(days, train + train[:1], val, tmp_path / "b", HybridConfig(**TINY), config, {})
    with pytest.raises(ValueError, match="batch_size"):
        train_hybrid(days, train[:2], val, tmp_path / "c", HybridConfig(**TINY), config, {})


def test_collate_and_checkpoint_guards(days, tmp_path):
    trials = [days.load(t) for t in days.ids("val")[:2]]
    vocab = SessionVocabulary.from_sessions(["t15.2023.08.11"], unseen="dedicated")
    batch = collate(trials, [[], []], vocab, 4)
    assert batch.context is None and batch.sessions.tolist() == [1, 1]
    torch.save({"format": "other"}, tmp_path / "x.pt")
    with pytest.raises(ValueError, match="Tomris-Hybrid"):
        load_hybrid(tmp_path / "x.pt")


def test_registered_plan_is_valid(tmp_path):
    plan = load_plan(Path("experiments/tomris-hybrid-2026.json"))
    names = {run["name"] for run in plan["runs"]}
    assert {"hybrid-s0", "gru-control-s0"} <= names
    for run in plan["runs"]:
        config = HybridConfig(**run.get("model", {}))
        assert HybridDecoder(config, 25) is not None
    bad = dict(plan, runs=plan["runs"][:1] * 2)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="duplicate"):
        load_plan(path)
    bad = dict(plan, runs=[dict(plan["runs"][0], train_partitions=["test"])])
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="partitions"):
        load_plan(path)
    verify_frozen_plan(plan)
    with pytest.raises(ValueError, match="freeze"):
        verify_frozen_plan(dict(plan, frozen_sha256=None))
    with pytest.raises(ValueError, match="does not match"):
        verify_frozen_plan(dict(plan, name="tampered"))


# --- Track C few-shot calibration ---


@pytest.fixture
def calib_setup():
    seed_everything(small_train())
    days = FakeDataset({"t15.2023.08.11": "train", "t15.2023.10.01": "val",
                        "t15.2023.10.05": "val"}, per_day=7)  # fmt: skip
    train, val = days.ids("train"), days.ids("val")
    scaler = GlobalStandardizer().fit(days.iter_trials(train))
    vocab = SessionVocabulary.from_sessions(days.sessions(train), unseen="dedicated")
    model = HybridDecoder(HybridConfig(**TINY), len(vocab.sessions))
    bank = ContextBank(days, val, scaler, 6, keep=set(val))
    return days, val, scaler, vocab, model, bank


def test_split_takes_first_trials_of_each_day(calib_setup):
    days, val, _, _, _, bank = calib_setup
    split = calibration_split(bank, val, 3)
    assert set(split) == {"t15.2023.10.01", "t15.2023.10.05"}
    for session, (shots, rest) in split.items():
        order = bank.day_trials[session]
        assert shots == order[:3] and rest == order[3:]
        assert not set(shots) & set(rest)


def test_only_day_state_and_head_are_trainable(calib_setup):
    model = calib_setup[4]
    adapted = adapted_parameters(model)
    names = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert names <= {"day_encoder", "adapter", "final_norm", "articulator", "residual_head",
                     "blank_shift"}  # fmt: skip
    assert "stages" not in names and "patch" not in names
    assert len(adapted) == sum(p.requires_grad for p in model.parameters())


def test_calibration_leaves_input_model_and_frozen_parts_untouched(calib_setup):
    days, val, scaler, vocab, model, bank = calib_setup
    before = {k: v.clone() for k, v in model.state_dict().items()}
    config = CalibrationConfig(shots=3, steps=(0, 2), batch_size=2, learning_rate=1e-2)
    results = calibrate(model, days, val, bank, scaler, vocab, small_train(), config,
                        log=lambda _: None)  # fmt: skip
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    zero, two = results[0], results[2]
    assert zero[0]["n_trials"] == two[0]["n_trials"] == len(val) - 2 * 3
    assert {r["track"] for r in two[1]} == {"C"}
    shots = {t for s, _ in calibration_split(bank, val, 3).values() for t in s}
    assert not shots & {r["trial_id"] for r in two[1]}
    assert all(np.isfinite(p).all() for p in two[2].values())
    again = calibrate(model, days, val, bank, scaler, vocab, small_train(), config,
                      log=lambda _: None)  # fmt: skip
    assert again[2][0]["per"] == two[0]["per"]


def test_calibration_config_validation():
    with pytest.raises(ValueError):
        CalibrationConfig(shots=0)
    with pytest.raises(ValueError):
        CalibrationConfig(learning_rate=0)
    assert CalibrationConfig(steps=(5, 0, 5)).steps == (0, 5)


def test_fine_tune_from_checkpoint_reuses_its_preprocessing(days, tmp_path):
    train, val = days.ids("train"), days.ids("val")
    model_config = HybridConfig(**TINY)
    train_hybrid(days, train, val, tmp_path / "base", model_config, small_train(), {"p": 1},
                 log=lambda _: None)  # fmt: skip
    init = torch.load(tmp_path / "base/best.pt", weights_only=True)
    summary = train_hybrid(
        days, train + val, [], tmp_path / "ft", model_config, small_train(steps=2), {"p": 2},
        log=lambda _: None, init=init,
    )  # fmt: skip
    assert summary["steps_run"] == 2 and summary["val_per"] is None
    tuned = torch.load(tmp_path / "ft/best.pt", weights_only=True)
    assert tuned["standardizer"] == init["standardizer"]
    assert tuned["vocabulary"] == init["vocabulary"]
    assert torch.equal(tuned["weights"]["day_encoder.pca_basis"],
                       init["ema_weights"]["day_encoder.pca_basis"])  # fmt: skip
    assert not torch.equal(tuned["weights"]["patch.weight"], init["ema_weights"]["patch.weight"])
    with pytest.raises(ValueError, match="architecture"):
        train_hybrid(days, train, val, tmp_path / "bad", replace(model_config, width=40),
                     small_train(), {"p": 3}, init=init)  # fmt: skip


def test_hybrid_train_rejects_unknown_run_before_opening_data(tmp_path: Path) -> None:
    from paralysis_pipeline import hybrid_train

    plan = Path(__file__).resolve().parents[1] / "experiments" / "tomris-hybrid-2026.json"
    argv = ["train", "--plan", str(plan), "--run", "no-such-run", "--out", str(tmp_path)]
    with pytest.raises(SystemExit, match="unknown run 'no-such-run'; plan defines: "):
        hybrid_train.main(argv)
