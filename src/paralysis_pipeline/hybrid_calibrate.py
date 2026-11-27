"""Track C: few-shot labelled calibration of the day-state path and the output head.

For every evaluated day the first ``shots`` labelled trials in day order (the trial
index of the source file; the source has no timestamps, so this order is assumed to be
chronological) are used with their labels. Only the Day-State Encoder (summary MLP,
pooling, prior), its FiLM + rank-r adapter and the output head (final norm,
articulatory and residual projections, drift-calibrated blank) are updated; the patch
embedding, router, MGSM ladder and intermediate head stay frozen. Each day starts again
from the same checkpoint. Evaluation uses the *remaining* trials of the day only, with
the same causal unlabelled context as track A1, so track C is never mixed with A1.

Track C is a calibration protocol (as in clinical recalibration), not a contribution.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

from paralysis_pipeline.augment import AugmentConfig, augment_trial
from paralysis_pipeline.evaluate import summarize
from paralysis_pipeline.hybrid import HybridDecoder
from paralysis_pipeline.hybrid_train import (
    ContextBank,
    HybridTrainConfig,
    collate,
    config_from_json,
    evaluate_hybrid,
    hybrid_loss,
    load_hybrid,
    load_plan,
    verify_frozen_plan,
)

ADAPTED = ("day_encoder", "adapter", "final_norm", "articulator", "residual_head", "head",
           "blank_shift")  # fmt: skip
LIGHT_AUGMENT = AugmentConfig(
    white_noise=0.3, channel_offset=0.1, random_walk=0.01, time_masks=1, max_mask_s=0.3,
    channel_dropout=0.05, day_transform_prob=0.0,
)  # fmt: skip


@dataclass(frozen=True)
class CalibrationConfig:
    shots: int = 50
    steps: tuple[int, ...] = (50, 100, 200, 400)
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    batch_size: int = 16
    seed: int = 0
    augment: AugmentConfig = field(default_factory=lambda: LIGHT_AUGMENT)

    def __post_init__(self) -> None:
        if isinstance(self.augment, dict):
            object.__setattr__(self, "augment", AugmentConfig(**self.augment))
        object.__setattr__(self, "steps", tuple(sorted({int(s) for s in self.steps})))
        if self.shots < 1 or self.batch_size < 1 or not self.steps or self.steps[0] < 0:
            raise ValueError("shots and batch size must be positive and steps nonnegative")
        if not self.learning_rate > 0 or self.weight_decay < 0:
            raise ValueError("learning rate must be positive and weight decay nonnegative")

    def to_json(self) -> dict:
        payload = asdict(self)
        payload["steps"] = list(self.steps)
        return payload


def calibration_split(
    bank: ContextBank, ids: Sequence[str], shots: int
) -> dict[str, tuple[list[str], list[str]]]:
    """Per session: (first ``shots`` labelled trials in day order, remaining trials)."""
    wanted = set(ids)
    split = {}
    for session, trials in bank.day_trials.items():
        day = [t for t in trials if t in wanted]
        if day:
            split[session] = (day[:shots], day[shots:])
    return split


def adapted_parameters(model: HybridDecoder) -> list[nn.Parameter]:
    """Freeze everything except the day-state path and the output head."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    chosen = []
    for name in ADAPTED:
        module = getattr(model, name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad_(True)
                chosen.append(parameter)
    if not chosen:
        raise ValueError("model has no day-state or head parameters to calibrate")
    return chosen


def _calibration_mode(model: HybridDecoder) -> None:
    """No dropout or group dropout; GRUs stay in train mode only so cuDNN can backprop."""
    model.eval()
    for module in model.modules():
        if isinstance(module, nn.GRU):
            module.train()


def calibration_batch(
    dataset, bank, standardizer, vocabulary, shots: Sequence[str], config, context_limit,
    stride: int, session_index: int, step: int,
):  # fmt: skip
    """Deterministic in (seed, session, step); context = earlier trials of the day."""
    rng = np.random.default_rng([config.seed, session_index, step])
    size = min(config.batch_size, len(shots))
    chosen = rng.choice(len(shots), size, replace=False)
    trials, contexts = [], []
    for index in chosen:
        tid = shots[int(index)]
        trial = bank.trial(dataset, standardizer, tid)
        assert trial.phonemes is not None
        features = augment_trial(
            trial.features, trial.phonemes, rng, config.augment,
            bin_ms=trial.bin_ms, output_stride=stride,
        )  # fmt: skip
        trials.append(replace(trial, features=features))
        earlier = bank.previous(tid, context_limit)
        contexts.append([bank.bank[c].astype(np.float32) for c in earlier])
    return collate(trials, contexts, vocabulary, bank.frames)


def calibrate(
    model: HybridDecoder,
    dataset,
    ids: Sequence[str],
    bank: ContextBank,
    standardizer,
    vocabulary,
    train_config: HybridTrainConfig,
    config: CalibrationConfig,
    *,
    device: str = "cpu",
    log=print,
) -> dict[int, tuple[dict, list[dict], dict[str, np.ndarray]]]:
    """Track C results after every step count in ``config.steps`` (0 = no calibration)."""
    loss_config = replace(train_config, day_weight=0.0)
    split = calibration_split(bank, ids, config.shots)
    results: dict[int, tuple[list[dict], dict[str, np.ndarray]]] = {
        s: ([], {}) for s in config.steps
    }
    for session_index, (session, (shots, rest)) in enumerate(sorted(split.items())):
        if not rest:
            continue
        day_model = copy.deepcopy(model).to(device)
        optimizer = torch.optim.AdamW(
            adapted_parameters(day_model), lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )  # fmt: skip
        step = 0
        for target in config.steps:
            while step < target:
                _calibration_mode(day_model)
                batch = calibration_batch(
                    dataset, bank, standardizer, vocabulary, shots, config,
                    train_config.eval_context, day_model.config.patch_stride,
                    session_index, step + 1,
                ).to(device)  # fmt: skip
                optimizer.zero_grad(set_to_none=True)
                loss, _ = hybrid_loss(day_model, batch, loss_config)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"{session}: non-finite calibration loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in day_model.parameters() if p.requires_grad], 5.0
                )
                optimizer.step()
                step += 1
            metrics, records, posteriors = evaluate_hybrid(
                day_model, dataset, rest, bank, standardizer, vocabulary, track="A1",
                context_limit=train_config.eval_context,
                batch_size=train_config.eval_batch_size, device=device, keep_log_probs=True,
            )  # fmt: skip
            for record in records:
                record["track"] = "C"
                record["calibration_trials"] = len(shots)
            results[target][0].extend(records)
            results[target][1].update(posteriors)
            log(json.dumps({"session": session, "shots": len(shots), "evaluated": len(rest),
                            "steps": target, "per": metrics["per"]}))  # fmt: skip
    return {s: (summarize(r), r, p) for s, (r, p) in results.items()}


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wiring
    from paralysis_pipeline.hybrid_train import _open_dataset, seed_everything

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="prepared 'full' directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--shots", type=int, default=50)
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 50, 100, 200, 400])
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    if args.split == "test":
        try:
            verify_frozen_plan(plan)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a fresh output directory")
    config = CalibrationConfig(
        shots=args.shots, steps=tuple(args.steps), learning_rate=args.lr,
        weight_decay=args.weight_decay, batch_size=args.batch_size, seed=args.seed,
    )  # fmt: skip
    dataset = _open_dataset(plan, args.data)
    model, vocabulary, standardizer, payload = load_hybrid(args.checkpoint, "cpu")
    train_config = config_from_json(HybridTrainConfig, payload["train_config"])
    seed_everything(replace(train_config, device=args.device, seed=args.seed))
    ids = dataset.ids(args.split)
    bank = ContextBank(dataset, ids, standardizer, train_config.bank_frames, keep=set(ids))
    results = calibrate(
        model, dataset, ids, bank, standardizer, vocabulary, train_config, config,
        device=args.device,
    )  # fmt: skip
    args.out.mkdir(parents=True)
    summary = {"split": args.split, "checkpoint": str(args.checkpoint),
               "calibration": config.to_json(), "per_by_steps": {}}  # fmt: skip
    for steps, (metrics, records, posteriors) in results.items():
        directory = args.out / f"steps-{steps}"
        directory.mkdir()
        metrics = metrics | {"track": "C", "split": args.split, "calibration_steps": steps,
                             "calibration": config.to_json()}  # fmt: skip
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
        with (directory / "predictions.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record) + "\n")
        np.savez_compressed(directory / "log_probs.npz", **posteriors)
        summary["per_by_steps"][steps] = metrics["per"]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
