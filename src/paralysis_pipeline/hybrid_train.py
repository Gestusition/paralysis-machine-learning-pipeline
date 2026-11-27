"""Step-based training and track-aware evaluation for Tomris-Hybrid and its GRU control.

The same recipe (global standardization, seeded augmentation, coherent synthetic day
transforms, recency-weighted sampling, EMA, auxiliary CTC losses) trains both
``backbone='mgsm'`` and ``backbone='gru'``, so architecture and recipe effects separate.

Evaluation tracks (frozen before any test decoding):

* ``A0`` strict zero-shot: no information from the evaluated day (DSE uses its prior).
* ``A1`` causal unlabelled: features (never labels) of *earlier* trials of the same day.

Checkpoint selection uses validation greedy PER of the EMA weights only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from paralysis_pipeline import articulatory
from paralysis_pipeline.augment import AugmentConfig, DayTransform, augment_trial
from paralysis_pipeline.data import N_FEATURES, Trial, post_implant_day
from paralysis_pipeline.evaluate import edit_counts, greedy_decode, summarize
from paralysis_pipeline.hybrid import HybridConfig, HybridDecoder, parameter_count, time_mask
from paralysis_pipeline.preprocessing import GlobalStandardizer, SessionVocabulary
from paralysis_pipeline.train import ctc_loss, ids_digest

TRACKS = ("A0", "A1")
FORMAT = "tomris-hybrid-1"


@dataclass(frozen=True)
class HybridTrainConfig:
    steps: int = 50_000
    warmup: int = 1_000
    batch_size: int = 32
    learning_rate: float = 1e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.05
    ema_decay: float = 0.999
    eval_every: int = 1_000
    patience: int = 10
    seed: int = 0
    device: str = "cpu"
    threads: int = 4
    inter_weight: float = 0.3
    tier_weight: float = 0.1
    day_weight: float = 0.05
    infonce_tau: float = 0.1
    recency_fraction: float = 0.5
    recency_days: float = 60.0
    context_sizes: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)
    bank_frames: int = 32
    eval_context: int = 32
    eval_batch_size: int = 32
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def __post_init__(self) -> None:
        if isinstance(self.augment, dict):
            object.__setattr__(self, "augment", AugmentConfig(**self.augment))
        object.__setattr__(self, "context_sizes", tuple(int(k) for k in self.context_sizes))
        positive = (
            self.steps,
            self.batch_size,
            self.eval_every,
            self.patience,
            self.threads,
            self.bank_frames,
            self.eval_batch_size,
        )
        if min(positive) < 1 or self.warmup < 0 or self.eval_context < 0:
            raise ValueError("step, batch, evaluation and context sizes must be positive")
        if not self.context_sizes or min(self.context_sizes) < 0:
            raise ValueError("context_sizes must be nonempty and nonnegative")
        rates = (self.learning_rate, self.infonce_tau, self.recency_days)
        if any(not math.isfinite(v) or v <= 0 for v in rates):
            raise ValueError("learning rate, InfoNCE temperature and recency scale must be > 0")
        weights = (self.weight_decay, self.inter_weight, self.tier_weight, self.day_weight)
        if any(not math.isfinite(v) or v < 0 for v in weights):
            raise ValueError("loss weights and weight decay must be nonnegative")
        if not 0 <= self.ema_decay < 1 or not 0 <= self.recency_fraction <= 1:
            raise ValueError("ema_decay must be in [0, 1) and recency_fraction in [0, 1]")
        if not 0 < self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in (0, 1]")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")

    def to_json(self) -> dict:
        payload = asdict(self)
        payload["context_sizes"] = list(self.context_sizes)
        return payload


def config_from_json(cls, payload: dict):
    names = {f.name for f in fields(cls)}
    unknown = set(payload) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**payload)


def seed_everything(config: HybridTrainConfig) -> None:
    import os
    import random

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; install a CUDA-enabled PyTorch wheel")


def learning_rate(config: HybridTrainConfig, step: int) -> float:
    """Linear warmup then cosine decay to ``min_lr_ratio`` (``step`` counts from 1)."""
    if config.warmup and step <= config.warmup:
        return config.learning_rate * step / config.warmup
    progress = min(1.0, (step - config.warmup) / max(1, config.steps - config.warmup))
    floor = config.min_lr_ratio
    return config.learning_rate * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


class ContextBank:
    """Globally standardized trials plus a fixed frame subsample per trial.

    The subsample feeds the Day-State Encoder. It contains features only; labels of
    context trials are never read. Same-day order follows the trial index.
    """

    def __init__(
        self,
        dataset,
        ids: Sequence[str],
        standardizer: GlobalStandardizer,
        frames: int,
        *,
        keep: set[str] | None = None,
    ) -> None:
        self.frames = frames
        self.bank: dict[str, np.ndarray] = {}
        self.trials: dict[str, Trial] = {}
        self.session: dict[str, str] = {}
        self.order: dict[str, int] = {}
        by_session: dict[str, list[tuple[int, str]]] = {}
        for tid in ids:
            trial = standardizer.transform_trial(dataset.load(tid))
            seed = int.from_bytes(hashlib.sha256(tid.encode()).digest()[:8], "little")
            rng = np.random.default_rng(seed)
            n = len(trial.features)
            index = np.sort(rng.choice(n, frames, replace=n < frames))
            self.bank[tid] = trial.features[index].astype(np.float16)
            if keep is None or tid in keep:
                self.trials[tid] = replace(trial, features=trial.features.astype(np.float16))
            info = dataset.info(tid)
            self.session[tid] = info.session
            by_session.setdefault(info.session, []).append((info.block, info.trial, tid))
        self.day_trials = {s: [t for _, _, t in sorted(v)] for s, v in by_session.items()}
        for trials in self.day_trials.values():
            for position, tid in enumerate(trials):
                self.order[tid] = position

    def trial(self, dataset, standardizer: GlobalStandardizer, tid: str) -> Trial:
        cached = self.trials.get(tid)
        if cached is None:
            return standardizer.transform_trial(dataset.load(tid))
        return replace(cached, features=cached.features.astype(np.float32))

    def previous(self, tid: str, limit: int) -> list[str]:
        """Most recent earlier trials of the same day (causal A1 context)."""
        day = self.day_trials[self.session[tid]]
        position = self.order[tid]
        return day[max(0, position - limit) : position] if limit else []

    def others(self, tid: str, exclude: set[str]) -> list[str]:
        return [t for t in self.day_trials[self.session[tid]] if t != tid and t not in exclude]

    def pca(self, ids: Sequence[str], components: int) -> tuple[np.ndarray, np.ndarray]:
        """Training-only PCA basis of the bank frames for DSE second-moment summaries."""
        frames = np.concatenate([self.bank[t].astype(np.float64) for t in ids])
        mean = frames.mean(0)
        covariance = np.cov(frames - mean, rowvar=False)
        values, vectors = np.linalg.eigh(covariance)
        basis = vectors[:, np.argsort(values)[::-1][:components]]
        return mean.astype(np.float32), basis.astype(np.float32)


def recency_weights(dataset, ids: Sequence[str], fraction: float, days: float) -> np.ndarray:
    day = np.array([post_implant_day(dataset.info(t).session) for t in ids], dtype=np.float64)
    recent = np.exp((day - day.max()) / days)
    return (1 - fraction) / len(ids) + fraction * recent / recent.sum()


def _pad_context(
    groups: Sequence[Sequence[np.ndarray]], frames: int
) -> tuple[Tensor | None, Tensor | None]:
    width = max((len(g) for g in groups), default=0)
    if not width:
        return None, None
    context = np.zeros((len(groups), width, frames, N_FEATURES), dtype=np.float32)
    mask = np.zeros((len(groups), width), dtype=bool)
    for row, group in enumerate(groups):
        for column, values in enumerate(group):
            context[row, column] = values
            mask[row, column] = True
    return torch.from_numpy(context), torch.from_numpy(mask)


@dataclass
class HybridBatch:
    features: Tensor
    lengths: Tensor
    labels: Tensor
    label_lengths: Tensor
    sessions: Tensor
    context: Tensor | None
    context_mask: Tensor | None
    alt_context: Tensor | None = None
    alt_mask: Tensor | None = None

    def to(self, device: str) -> HybridBatch:
        def move(value):
            return value.to(device) if value is not None else None

        return HybridBatch(*(move(getattr(self, f.name)) for f in fields(self)))


def collate(
    trials: Sequence[Trial],
    contexts: Sequence[Sequence[np.ndarray]],
    vocabulary: SessionVocabulary,
    frames: int,
    alt_contexts: Sequence[Sequence[np.ndarray]] | None = None,
) -> HybridBatch:
    lengths = np.array([len(t.features) for t in trials], dtype=np.int64)
    label_lengths = np.array([len(t.phonemes) for t in trials], dtype=np.int64)  # type: ignore[arg-type]
    features = np.zeros((len(trials), lengths.max(), N_FEATURES), dtype=np.float32)
    labels = np.zeros((len(trials), label_lengths.max()), dtype=np.int64)
    for row, trial in enumerate(trials):
        features[row, : lengths[row]] = trial.features
        labels[row, : label_lengths[row]] = trial.phonemes  # type: ignore[index]
    context, mask = _pad_context(contexts, frames)
    alt, alt_mask = _pad_context(alt_contexts, frames) if alt_contexts else (None, None)
    return HybridBatch(
        torch.from_numpy(features),
        torch.from_numpy(lengths),
        torch.from_numpy(labels),
        torch.from_numpy(label_lengths),
        torch.tensor([vocabulary.index(t.session) for t in trials], dtype=torch.int64),
        context,
        mask,
        alt,
        alt_mask,
    )


def training_batch(
    dataset,
    bank: ContextBank,
    standardizer: GlobalStandardizer,
    vocabulary: SessionVocabulary,
    train_ids: Sequence[str],
    weights: np.ndarray,
    config: HybridTrainConfig,
    model_config: HybridConfig,
    step: int,
) -> HybridBatch:
    """Deterministic function of (seed, step): sampling, contexts and augmentation."""
    rng = np.random.default_rng([config.seed, step])
    chosen = rng.choice(len(train_ids), config.batch_size, replace=False, p=weights)
    trials, contexts, alternates = [], [], []
    for index in chosen:
        tid = train_ids[int(index)]
        trial = bank.trial(dataset, standardizer, tid)
        earlier = bank.previous(tid, len(bank.day_trials[bank.session[tid]]))
        k = min(int(rng.choice(config.context_sizes)), len(earlier))
        picked = [earlier[i] for i in np.sort(rng.choice(len(earlier), k, replace=False))]
        pool = bank.others(tid, set(picked))
        alt_k = min(max(k, 4), len(pool))
        alternate = [pool[i] for i in rng.choice(len(pool), alt_k, replace=False)] if alt_k else []
        transform = DayTransform.sample(rng, config.augment)
        features = transform.apply(trial.features)
        assert trial.phonemes is not None
        features = augment_trial(
            features,
            trial.phonemes,
            rng,
            config.augment,
            bin_ms=trial.bin_ms,
            output_stride=model_config.patch_stride,
        )
        trials.append(replace(trial, features=features))
        contexts.append([transform.apply(bank.bank[c].astype(np.float32)) for c in picked])
        alternates.append([transform.apply(bank.bank[c].astype(np.float32)) for c in alternate])
    return collate(trials, contexts, vocabulary, bank.frames, alternates)


def _tier_targets(labels: Tensor, label_lengths: Tensor) -> dict[str, Tensor]:
    return {
        tier: torch.as_tensor(articulatory.tier_lookup(tier))[labels.cpu()]
        * time_mask(label_lengths.cpu(), labels.shape[1])
        for tier in articulatory.TIERS
    }


def masked_ctc(logits: Tensor, labels: Tensor, lengths: Tensor, label_lengths: Tensor) -> Tensor:
    """Mean CTC over trials whose (tier) targets are feasible; infeasible ones are skipped."""
    labels, lengths, label_lengths = labels.cpu(), lengths.cpu(), label_lengths.cpu()
    repeats = (
        (labels[:, 1:] == labels[:, :-1])
        & time_mask((label_lengths - 1).clamp_min(0), labels.shape[1] - 1)
    ).sum(-1)
    feasible = lengths >= label_lengths + repeats
    if not feasible.any():
        return logits.sum() * 0
    keep = feasible.to(logits.device)
    losses = torch.nn.functional.ctc_loss(
        logits[keep].log_softmax(-1).transpose(0, 1).cpu(),
        labels[feasible],
        lengths[feasible],
        label_lengths[feasible],
        blank=0,
        reduction="none",
        zero_infinity=False,
    )
    return (losses / label_lengths[feasible]).mean()


def info_nce(first: Tensor, second: Tensor, valid: Tensor, tau: float) -> Tensor:
    if int(valid.sum()) < 2:
        return first.sum() * 0
    a = torch.nn.functional.normalize(first[valid], dim=-1)
    b = torch.nn.functional.normalize(second[valid], dim=-1)
    logits = a @ b.T / tau
    target = torch.arange(len(a), device=a.device)
    return torch.nn.functional.cross_entropy(logits, target)


def forward(model: HybridDecoder, batch: HybridBatch) -> dict[str, Tensor]:
    return model(batch.features, batch.lengths, batch.context, batch.context_mask, batch.sessions)


def hybrid_loss(
    model: HybridDecoder, batch: HybridBatch, config: HybridTrainConfig
) -> tuple[Tensor, dict[str, float]]:
    out = forward(model, batch)
    lengths = out["lengths"]
    parts = {"ctc": ctc_loss(out["logits"], batch.labels, lengths, batch.label_lengths)}
    if "inter_logits" in out and config.inter_weight:
        parts["inter"] = config.inter_weight * ctc_loss(
            out["inter_logits"], batch.labels, lengths, batch.label_lengths
        )
    if model.config.articulatory_head and config.tier_weight:
        targets = _tier_targets(batch.labels, batch.label_lengths)
        parts["tier"] = config.tier_weight * sum(
            masked_ctc(out[f"tier_{tier}"], targets[tier], lengths, batch.label_lengths)
            for tier in articulatory.TIERS
        )
    if (
        model.config.dse == "amortized"
        and config.day_weight
        and batch.context is not None
        and batch.alt_context is not None
    ):
        assert batch.context_mask is not None and batch.alt_mask is not None
        alt = model.day_encoder(batch.alt_context, batch.alt_mask, len(batch.features))
        valid = batch.context_mask.any(-1) & batch.alt_mask.any(-1)
        parts["day"] = config.day_weight * info_nce(
            out["day_state"], alt, valid, config.infonce_tau
        )
    total = sum(parts.values())
    return total, {k: float(v.detach()) for k, v in parts.items()}


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, value in model.state_dict().items():
            if value.dtype.is_floating_point:
                self.shadow[name].mul_(self.decay).add_(value.detach(), alpha=1 - self.decay)
            else:
                self.shadow[name].copy_(value)


def _contexts_for(
    bank: ContextBank, ids: Sequence[str], track: str, limit: int
) -> list[list[np.ndarray]]:
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}")
    if track == "A0":
        return [[] for _ in ids]
    return [[bank.bank[c].astype(np.float32) for c in bank.previous(t, limit)] for t in ids]


@torch.inference_mode()
def evaluate_hybrid(
    model: HybridDecoder,
    dataset,
    ids: Sequence[str],
    bank: ContextBank,
    standardizer: GlobalStandardizer,
    vocabulary: SessionVocabulary,
    *,
    track: str = "A1",
    context_limit: int = 32,
    batch_size: int = 32,
    device: str = "cpu",
    keep_log_probs: bool = False,
) -> tuple[dict, list[dict], dict[str, np.ndarray]]:
    """Greedy (neural) PER for one track; optionally return per-trial log-posteriors."""
    model.eval()
    records, posteriors = [], {}
    for start in range(0, len(ids), batch_size):
        chunk = list(ids[start : start + batch_size])
        trials = [bank.trial(dataset, standardizer, t) for t in chunk]
        batch = collate(
            trials, _contexts_for(bank, chunk, track, context_limit), vocabulary, bank.frames
        ).to(device)
        out = forward(model, batch)
        lengths = out["lengths"]
        hypotheses = greedy_decode(out["logits"], lengths)
        log_probs = out["logits"].log_softmax(-1).cpu().numpy() if keep_log_probs else None
        for row, (tid, trial, hyp) in enumerate(zip(chunk, trials, hypotheses, strict=True)):
            assert trial.phonemes is not None
            reference = trial.phonemes.tolist()
            records.append(
                {
                    "trial_id": tid,
                    "session": trial.session,
                    "track": track,
                    "reference": reference,
                    "hypothesis": hyp,
                    "n_reference": len(reference),
                    **edit_counts(reference, hyp),
                }
            )
            if log_probs is not None:
                posteriors[tid] = log_probs[row, : int(lengths[row])]
    return summarize(records), records, posteriors


def save_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_hybrid(path: Path | str, device: str = "cpu", *, ema: bool = True) -> tuple:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError("not a Tomris-Hybrid checkpoint")
    if payload["articulatory_sha256"] != articulatory.TABLE_SHA256:
        raise ValueError("articulatory feature table changed since this checkpoint was saved")
    config = HybridConfig(**payload["model_config"])
    vocabulary = SessionVocabulary.from_json(payload["vocabulary"])
    model = HybridDecoder(config, len(vocabulary.sessions))
    model.load_state_dict(payload["ema_weights" if ema else "weights"])
    model.to(device).eval()
    standardizer = GlobalStandardizer.from_json(payload["standardizer"])
    return model, vocabulary, standardizer, payload


def train_hybrid(
    dataset,
    train_ids: Sequence[str],
    val_ids: Sequence[str],
    out: Path,
    model_config: HybridConfig,
    config: HybridTrainConfig,
    provenance: dict,
    *,
    resume: bool = False,
    log=print,
    progress_every: int = 100,
    init: dict | None = None,
) -> dict:
    """Train with validation-only selection; ``val_ids=[]`` trains a fixed step budget.

    ``progress_every`` only prints speed/ETA lines; it never changes training.
    ``init`` is a saved checkpoint payload to fine-tune from: its EMA weights, global
    standardizer, session vocabulary and DSE PCA basis are reused unchanged, so the
    input distribution stays the one the checkpoint was trained on.
    """
    train_ids, val_ids = list(train_ids), list(val_ids)
    if not train_ids or set(train_ids) & set(val_ids):
        raise ValueError("training IDs must be nonempty and disjoint from validation")
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("duplicate training or validation IDs")
    if config.batch_size > len(train_ids):
        raise ValueError("batch_size exceeds the number of training trials")
    seed_everything(config)
    state = None
    if resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        expected = (
            asdict(model_config),
            config.to_json(),
            provenance,
            train_ids,
            val_ids,
        )
        actual = tuple(
            state[k] for k in ("model_config", "train_config", "provenance", "train_ids", "val_ids")
        )
        if json.loads(json.dumps(expected)) != json.loads(json.dumps(actual)):
            raise ValueError("resume configuration or dataset differs from saved state")
        standardizer = GlobalStandardizer.from_json(state["standardizer"])
        vocabulary = SessionVocabulary.from_json(state["vocabulary"])
    elif init is not None:
        if init.get("format") != FORMAT or init["articulatory_sha256"] != articulatory.TABLE_SHA256:
            raise ValueError("init is not a compatible Tomris-Hybrid checkpoint")
        if HybridConfig(**init["model_config"]) != model_config:
            raise ValueError("init checkpoint architecture differs from the run's model config")
        out.mkdir(parents=True, exist_ok=False)
        standardizer = GlobalStandardizer.from_json(init["standardizer"])
        vocabulary = SessionVocabulary.from_json(init["vocabulary"])
    else:
        out.mkdir(parents=True, exist_ok=False)
        standardizer = GlobalStandardizer().fit(dataset.iter_trials(train_ids))
        vocabulary = SessionVocabulary.from_sessions(
            dataset.sessions(train_ids), unseen="dedicated"
        )
    bank = ContextBank(
        dataset, train_ids + val_ids, standardizer, config.bank_frames, keep=set(train_ids)
    )
    model = HybridDecoder(model_config, len(vocabulary.sessions))
    if init is not None:
        # Weights include the DSE PCA buffers of the original (training-only) fit.
        model.load_state_dict(init["ema_weights"])
    elif model_config.dse == "amortized":
        mean, basis = bank.pca(train_ids, model_config.pca_components)
        model.day_encoder.set_pca(torch.from_numpy(mean), torch.from_numpy(basis))
    model.to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    ema = EMA(model, config.ema_decay)
    step, best, stale, history = 0, float("inf"), 0, []
    best_payload = None
    if state is not None:
        model.load_state_dict(state["weights"])
        ema.shadow = {k: v.to(config.device) for k, v in state["ema_weights"].items()}
        optimizer.load_state_dict(state["optimizer"])
        step, best, stale, history = state["step"], state["best"], state["stale"], state["history"]
        best_payload = state["best_checkpoint"]
        torch.set_rng_state(state["torch_rng"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    weights = recency_weights(dataset, train_ids, config.recency_fraction, config.recency_days)

    def payload(metrics: dict) -> dict:
        return {
            "format": FORMAT,
            "model_config": asdict(model_config),
            "model_name": model_config.display_name,
            "train_config": config.to_json(),
            "step": step,
            "val_metrics": metrics,
            "vocabulary": vocabulary.to_json(),
            "standardizer": standardizer.to_json(),
            "articulatory_sha256": articulatory.TABLE_SHA256,
            "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "ema_weights": {k: v.detach().cpu().clone() for k, v in ema.shadow.items()},
            "train_ids": train_ids,
            "val_ids": val_ids,
            "provenance": provenance,
        }

    def commit(current: dict) -> None:
        save_atomic(
            out / "last.pt",
            current
            | {
                "optimizer": optimizer.state_dict(),
                "best": best,
                "stale": stale,
                "history": history,
                "best_checkpoint": best_payload,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if config.device == "cuda" else [],
            },
        )

    if state is None:
        commit(payload({}))
    started = tick = time.monotonic()
    running: dict[str, float] = {}
    while step < config.steps and stale < config.patience:
        model.train()
        batch = training_batch(
            dataset,
            bank,
            standardizer,
            vocabulary,
            train_ids,
            weights,
            config,
            model_config,
            step + 1,
        ).to(config.device)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(config, step + 1)
        optimizer.zero_grad(set_to_none=True)
        loss, parts = hybrid_loss(model, batch, config)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss; no checkpoint selected")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        step += 1
        for key, value in parts.items():
            running[key] = running.get(key, 0.0) + value
        if progress_every and step % progress_every == 0 and step % config.eval_every:
            now = time.monotonic()
            pace = (now - tick) / progress_every
            tick = now
            remaining = pace * (config.steps - step) / 3600
            log(json.dumps({"progress_step": step, "s_per_step": round(pace, 3),
                            "eta_hours": round(remaining, 2)}))  # fmt: skip
        if step % config.eval_every and step != config.steps:
            continue
        count = config.eval_every if step % config.eval_every == 0 else step % config.eval_every
        row = {"step": step, **{f"train_{k}": v / count for k, v in running.items()}}
        running = {}
        metrics: dict = {}
        if val_ids:
            evaluator = HybridDecoder(model_config, len(vocabulary.sessions)).to(config.device)
            evaluator.load_state_dict(ema.shadow)
            metrics, _, _ = evaluate_hybrid(
                evaluator,
                dataset,
                val_ids,
                bank,
                standardizer,
                vocabulary,
                track="A1",
                context_limit=config.eval_context,
                batch_size=config.eval_batch_size,
                device=config.device,
            )
            row["val_per"] = metrics["per"]
        row["elapsed_s"] = (history[-1]["elapsed_s"] if history else 0) + (
            time.monotonic() - started
        )
        started = tick = time.monotonic()
        history.append(row)
        log(json.dumps(row))
        current = payload(metrics)
        if not val_ids or metrics["per"] < best:
            best = metrics.get("per", best)
            stale = 0
            best_payload = current
            save_atomic(out / "best.pt", best_payload)
        else:
            stale += 1
        commit(current)
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    with (out / "best.pt").open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "model_name": model_config.display_name,
        "model_config": asdict(model_config),
        "train_config": config.to_json(),
        "best_step": torch.load(out / "best.pt", weights_only=True)["step"],
        "val_per": best if val_ids else None,
        "steps_run": step,
        "parameters": parameter_count(model),
        "checkpoint_sha256": digest,
        "train_ids_sha256": ids_digest(train_ids),
        "val_ids_sha256": ids_digest(val_ids) if val_ids else None,
        "articulatory_sha256": articulatory.TABLE_SHA256,
        "provenance": provenance,
        "environment": {"torch": str(torch.__version__), "device": config.device},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def plan_digest(plan: dict) -> str:
    """Canonical SHA-256 of an experiment plan with ``frozen_sha256`` cleared."""
    canonical = json.dumps(plan | {"frozen_sha256": None}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_frozen_plan(plan: dict) -> None:
    """Require ``frozen_sha256`` to be set and match the canonical plan digest."""
    recorded = plan.get("frozen_sha256")
    if not recorded:
        raise ValueError("freeze the plan (frozen_sha256) before decoding the test split")
    expected = plan_digest(plan)
    if recorded != expected:
        raise ValueError(f"plan frozen_sha256 {recorded} does not match content digest {expected}")


def find_run(plan: dict, name: str) -> dict:
    """Return the named run, or exit with the list of valid run names."""
    for run in plan["runs"]:
        if run["name"] == name:
            return run
    available = ", ".join(run["name"] for run in plan["runs"])
    raise SystemExit(f"unknown run {name!r}; plan defines: {available}")


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text(encoding="utf-8"))
    names = [run["name"] for run in plan["runs"]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate run names in plan")
    for run in plan["runs"]:
        HybridConfig(**run.get("model", {}))
        config_from_json(HybridTrainConfig, run.get("training", {}))
        if set(run.get("train_partitions", ["train"])) - {"train", "val"}:
            raise ValueError("runs may train only on train/val partitions")
        if bool(run.get("init_checkpoint")) != bool(run.get("init_sha256")):
            raise ValueError("init_checkpoint and init_sha256 must be given together")
        if run.get("holdout_sessions") and "val" in run.get("train_partitions", ["train"]):
            raise ValueError("holdout runs add the other val days themselves; list only train")
    return plan


def _open_dataset(plan: dict, data: Path | None = None):  # pragma: no cover - needs real data
    """Open the plan's view; ``data`` points at another prepared ``full`` directory.

    A relocated preparation must carry the plan's frozen split table byte for byte.
    """
    from paralysis_pipeline.voice import VoiceDataset, digest

    directory = Path(data) if data is not None else Path(plan["data"])
    prepared = directory.parent / "splits" / "splits.csv"
    if data is not None and digest(prepared) != digest(Path(plan["splits"])):
        raise SystemExit(f"{prepared} differs from the frozen split table {plan['splits']}")
    return VoiceDataset(directory, plan["splits"], plan["representation"])


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wiring
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--plan", type=Path, required=True)
    train_cmd.add_argument("--run", required=True)
    train_cmd.add_argument("--out", type=Path, required=True)
    train_cmd.add_argument("--device", choices=("cpu", "cuda"))
    train_cmd.add_argument("--resume", action="store_true")
    eval_cmd = commands.add_parser("evaluate")
    eval_cmd.add_argument("--plan", type=Path, required=True)
    eval_cmd.add_argument("--checkpoint", type=Path, required=True)
    eval_cmd.add_argument("--split", choices=("val", "test"), default="val")
    eval_cmd.add_argument("--track", choices=TRACKS, default="A1")
    eval_cmd.add_argument("--out", type=Path, required=True)
    eval_cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for command in (train_cmd, eval_cmd):
        command.add_argument("--data", type=Path, help="prepared 'full' directory")
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    if args.command == "train":
        run = find_run(plan, args.run)
    dataset = _open_dataset(plan, args.data)
    if args.command == "train":
        training = dict(run.get("training", {}))
        if args.device:
            training["device"] = args.device
        partitions = run.get("train_partitions", ["train"])
        holdout = set(run.get("holdout_sessions", []))
        train_ids = [t for p in partitions for t in dataset.ids(p)]
        val_ids = [] if "val" in partitions else dataset.ids("val")
        if holdout:
            # Proxy check: train on train + the other val days, select on these val days.
            all_val = dataset.ids("val")
            val_ids = [t for t in all_val if dataset.info(t).session in holdout]
            train_ids += [t for t in all_val if dataset.info(t).session not in holdout]
            if {dataset.info(t).session for t in val_ids} != holdout:
                raise SystemExit("holdout_sessions must all be validation sessions")
        provenance = {"plan": str(args.plan), "run": args.run, "partitions": partitions}
        init = None
        if run.get("init_checkpoint"):
            path = Path(run["init_checkpoint"])
            with path.open("rb") as file:
                found = hashlib.file_digest(file, "sha256").hexdigest()
            if found != run["init_sha256"]:
                raise SystemExit(f"{path}: SHA-256 {found} differs from the plan's init_sha256")
            init = torch.load(path, map_location="cpu", weights_only=True)
            provenance |= {"init_checkpoint": str(path), "init_sha256": found}
        if holdout:
            provenance["holdout_sessions"] = sorted(holdout)
        summary = train_hybrid(
            dataset,
            train_ids,
            val_ids,
            args.out / args.run,
            HybridConfig(**run.get("model", {})),
            config_from_json(HybridTrainConfig, training),
            provenance,
            resume=args.resume,
            init=init,
        )
        print(json.dumps(summary, indent=2))
        return
    if args.split == "test":
        try:
            verify_frozen_plan(plan)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a fresh evaluation directory")
    model, vocabulary, standardizer, payload = load_hybrid(args.checkpoint, args.device)
    config = config_from_json(HybridTrainConfig, payload["train_config"])
    ids = dataset.ids(args.split)
    bank = ContextBank(dataset, ids, standardizer, config.bank_frames, keep=set())
    metrics, records, posteriors = evaluate_hybrid(
        model,
        dataset,
        ids,
        bank,
        standardizer,
        vocabulary,
        track=args.track,
        context_limit=config.eval_context,
        batch_size=config.eval_batch_size,
        device=args.device,
        keep_log_probs=True,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    np.savez_compressed(args.out / "log_probs.npz", **posteriors)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
