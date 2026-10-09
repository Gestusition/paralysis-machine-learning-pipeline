"""Seeded training, validation-only selection and self-contained safe checkpoints."""

import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.evaluate import evaluate
from paralysis_pipeline.model import ModelConfig, PhonemeDecoder, time_mask
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 20
    batch_size: int = 16
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    patience: int = 5
    seed: int = 0
    device: str = "cpu"
    threads: int = 4
    consistency_weight: float = 0.0
    noise_std: float = 0.05

    def __post_init__(self) -> None:
        if min(self.epochs, self.batch_size, self.patience, self.threads) < 1:
            raise ValueError("epochs, batch_size, patience and threads must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if any(
            not math.isfinite(v) or v < 0
            for v in (self.weight_decay, self.consistency_weight, self.noise_std)
        ):
            raise ValueError("regularization settings must be finite and nonnegative")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if self.seed < 0 or self.seed >= 2**32:
            raise ValueError("seed must be in [0, 2**32)")


def seed_everything(config: TrainConfig) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    if config.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; install a CUDA-enabled PyTorch wheel")


def ids_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def ctc_loss(logits: Tensor, labels: Tensor, lengths: Tensor, label_lengths: Tensor) -> Tensor:
    """Reject impossible alignments rather than hiding them with zero_infinity."""
    repeats = (
        (labels[:, 1:] == labels[:, :-1])
        & time_mask((label_lengths - 1).clamp_min(0), labels.shape[1] - 1)
    ).sum(-1)
    if torch.any(label_lengths < 1) or torch.any(lengths < label_lengths + repeats):
        raise ValueError("CTC-infeasible trial; keep stride 1 or disclose dropped trials")
    active = labels[time_mask(label_lengths, labels.shape[1])]
    if torch.any(active <= 0) or torch.any(active >= logits.shape[-1]):
        raise ValueError("CTC targets must be nonblank class IDs")
    # CPU CTC keeps CUDA training deterministic across supported backends. Autograd
    # transfers gradients back to the device; no cuDNN zero-infinity shortcuts.
    return torch.nn.functional.ctc_loss(
        logits.log_softmax(-1).transpose(0, 1).cpu(),
        labels.cpu(),
        lengths.cpu(),
        label_lengths.cpu(),
        blank=0,
        reduction="mean",
        zero_infinity=False,
    )


def consistency_loss(clean: Tensor, noisy: Tensor, lengths: Tensor) -> Tensor:
    target = clean.detach().softmax(-1)
    kl = torch.nn.functional.kl_div(noisy.log_softmax(-1), target, reduction="none").sum(-1)
    mask = time_mask(lengths, clean.shape[1])
    return kl[mask].mean()


def save_checkpoint(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def same_checkpoint(first: dict, second: dict) -> bool:
    """Compare a published selection with its recoverable copy without rewriting it."""
    if {k: v for k, v in first.items() if k != "weights"} != {
        k: v for k, v in second.items() if k != "weights"
    }:
        return False
    return first["weights"].keys() == second["weights"].keys() and all(
        torch.equal(value, second["weights"][name]) for name, value in first["weights"].items()
    )


def load_checkpoint(path: Path | str, device: str = "cpu") -> tuple:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != 1:
        raise ValueError("unsupported decoder checkpoint version")
    vocabulary = SessionVocabulary.from_json(payload["vocabulary"])
    scaler = SessionStandardizer.from_json(payload["standardizer"])
    model = PhonemeDecoder(ModelConfig(**payload["model_config"]), len(vocabulary.sessions))
    model.load_state_dict(payload["weights"])
    model.to(device).eval()
    return model, vocabulary, scaler, payload


def train(
    dataset: CompactDataset,
    train_ids: list[str],
    val_ids: list[str],
    out: Path,
    model_config: ModelConfig,
    config: TrainConfig,
    provenance: dict,
    *,
    resume: bool = False,
) -> dict:
    if not train_ids or not val_ids or set(train_ids) & set(val_ids):
        raise ValueError("training and validation must be nonempty and disjoint")
    if len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise ValueError("duplicate training or validation IDs")
    if resume:
        preview = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        pending = len(preview["history"]) < config.epochs and preview["stale"] < config.patience
        if (
            pending
            and config.device == "cuda"
            and model_config.architecture == "gru"
            and model_config.layers > 1
            and model_config.dropout > 0
        ):
            raise ValueError(
                "CUDA GRU dropout state does not replay bitwise; preserve the checkpoint and "
                "restart this run from its seed. Use dropout=0 from the start "
                "for resumable CUDA GRU."
            )
        del preview
    seed_everything(config)
    if resume:
        model, vocabulary, scaler, state = load_checkpoint(out / "last.pt", config.device)
        expected = (asdict(model_config), asdict(config), provenance, train_ids, val_ids)
        actual = tuple(
            state[k] for k in ("model_config", "train_config", "provenance", "train_ids", "val_ids")
        )
        if expected != actual:
            raise ValueError("resume configuration or dataset differs from saved state")
    else:
        out.mkdir(parents=True, exist_ok=False)
        vocabulary = SessionVocabulary.from_sessions(
            dataset.sessions(train_ids), unseen="dedicated"
        )
        scaler = SessionStandardizer().fit(dataset.iter_trials(train_ids))
        model = PhonemeDecoder(model_config, len(vocabulary.sessions)).to(config.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    best, best_loss, stale = float("inf"), float("inf"), 0
    history = []
    if resume:
        optimizer.load_state_dict(state["optimizer"])
        best, best_loss, stale = state["best"], state["best_loss"], state["stale"]
        history = state["history"]
        torch.set_rng_state(state["torch_rng"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    best_payload = state.get("best_checkpoint") if resume else None
    if resume and history and best_payload is None:
        # Preserve compatibility with the original format-1 experiment checkpoints.
        best_payload = torch.load(out / "best.pt", map_location="cpu", weights_only=True)

    def payload_at(epoch: int, metrics: dict) -> dict:
        return {
            "format_version": 1,
            "model_config": asdict(model_config),
            "model_name": model_config.display_name,
            "train_config": asdict(config),
            "epoch": epoch,
            "val_metrics": metrics,
            "vocabulary": vocabulary.to_json(),
            "standardizer": scaler.to_json(),
            "weights": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "train_ids": train_ids,
            "val_ids": val_ids,
            "provenance": provenance,
        }

    def commit_state(payload: dict) -> None:
        # last.pt is the sole epoch commit: it can reconstruct best.pt/history.json
        # if a process dies between the individual atomic file replacements.
        save_checkpoint(
            out / "last.pt",
            payload
            | {
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best,
                "best_loss": best_loss,
                "stale": stale,
                "best_checkpoint": best_payload,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if config.device == "cuda" else [],
            },
        )

    if not resume:
        # An interruption during the very first epoch must also be resumable.
        commit_state(payload_at(0, {}))
    elif best_payload is not None and "best_checkpoint" in state:
        # Republish only after configuration/provenance validation above.
        published = (
            torch.load(out / "best.pt", map_location="cpu", weights_only=True)
            if (out / "best.pt").exists()
            else None
        )
        if published is None or not same_checkpoint(published, best_payload):
            save_checkpoint(out / "best.pt", best_payload)
    started = time.monotonic()
    elapsed_before = history[-1]["elapsed_s"] if history else 0
    for epoch in range(len(history) + 1, config.epochs + 1):
        if stale >= config.patience:
            break
        model.train()
        total, n = 0.0, 0
        for batch in dataset.iter_batches(
            train_ids, config.batch_size, vocabulary, scaler, shuffle=True, seed=config.seed + epoch
        ):
            features = torch.as_tensor(batch.features, device=config.device)
            lengths = torch.as_tensor(batch.feature_lengths, device=config.device)
            sessions = torch.as_tensor(batch.session_index, device=config.device)
            labels = torch.as_tensor(batch.labels, device=config.device)
            label_lengths = torch.as_tensor(batch.label_lengths, device=config.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, lengths, sessions)
            loss = ctc_loss(logits, labels, lengths, label_lengths)
            if config.consistency_weight:
                noisy = model(
                    features + torch.randn_like(features) * config.noise_std, lengths, sessions
                )
                loss = loss + config.consistency_weight * consistency_loss(logits, noisy, lengths)
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite training loss; no checkpoint selected")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(features)
            n += len(features)
        metrics, _ = evaluate(
            model, dataset, val_ids, vocabulary, scaler, config.batch_size, config.device
        )
        row = {
            "epoch": epoch,
            "train_loss": total / n,
            "val_per": metrics["per"],
            "elapsed_s": elapsed_before + time.monotonic() - started,
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        # PER ties are broken using training loss, never held-out test information.
        payload = payload_at(epoch, metrics)
        improved = (metrics["per"], total / n) < (best, best_loss)
        if improved:
            best, best_loss, stale = metrics["per"], total / n, 0
            best_payload = payload
        else:
            stale += 1
        commit_state(payload)
        if improved:
            save_checkpoint(out / "best.pt", best_payload)
        (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if stale >= config.patience:
            break
    _, _, _, selected = load_checkpoint(out / "best.pt")
    # history.json is a derived view, including when resume takes no further steps.
    (out / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    with (out / "best.pt").open("rb") as file:
        checkpoint_digest = hashlib.file_digest(file, "sha256").hexdigest()
    summary = {
        "model_config": asdict(model_config),
        "model_name": model_config.display_name,
        "train_config": asdict(config),
        "best_epoch": selected["epoch"],
        "val_per": best,
        "epochs_run": len(history),
        "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_sha256": checkpoint_digest,
        "train_ids_sha256": ids_digest(train_ids),
        "val_ids_sha256": ids_digest(val_ids),
        "provenance": provenance,
        "environment": {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": config.device,
            "deterministic_algorithms": True,
        },
    }
    temporary = out / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out / "summary.json")
    return summary
