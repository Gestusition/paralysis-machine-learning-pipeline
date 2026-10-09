"""Greedy CTC decoding and corpus PER with trial-level reporting records."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from paralysis_pipeline.data import N_CLASSES
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.model import PhonemeDecoder
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary, make_batch


def edit_counts(reference: Sequence[int], hypothesis: Sequence[int]) -> dict[str, int]:
    """Levenshtein alignment, deterministic ties: match/substitute, delete, insert."""
    previous = [(i, 0, i, 0) for i in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(i, 0, 0, i)]
        for j, hyp in enumerate(hypothesis, 1):
            cost, sub, ins, delete = previous[j - 1]
            same = ref == hyp
            diagonal = (cost + (not same), sub + (not same), ins, delete)
            cost, sub, ins, delete = previous[j]
            deletion = (cost + 1, sub, ins, delete + 1)
            cost, sub, ins, delete = current[-1]
            insertion = (cost + 1, sub, ins + 1, delete)
            current.append(min((diagonal, deletion, insertion), key=lambda x: x[0]))
        previous = current
    errors, substitutions, insertions, deletions = previous[-1]
    return dict(
        errors=errors, substitutions=substitutions, insertions=insertions, deletions=deletions
    )


def greedy_decode(logits: Tensor, lengths: Tensor) -> list[list[int]]:
    if logits.ndim != 3 or logits.shape[-1] != N_CLASSES:
        raise ValueError("logits must have shape (batch, time, 41)")
    if (
        lengths.shape != (logits.shape[0],)
        or lengths.dtype not in (torch.int32, torch.int64)
        or torch.any(lengths < 1)
        or torch.any(lengths > logits.shape[1])
    ):
        raise ValueError("decoding lengths must be integers within the padded time dimension")
    if not torch.isfinite(logits).all():
        raise ValueError("decoding requires finite logits")
    paths = logits.argmax(-1).cpu().tolist()
    results = []
    for path, length in zip(paths, lengths.cpu().tolist(), strict=True):
        sequence, previous = [], -1
        for token in path[:length]:
            if token and token != previous:
                sequence.append(token)
            previous = token
        results.append(sequence)
    return results


def summarize(records: Sequence[dict]) -> dict:
    if not records or len({r["trial_id"] for r in records}) != len(records):
        raise ValueError("evaluation needs nonempty, unique trial IDs")
    tokens = sum(r["n_reference"] for r in records)
    if not tokens:
        raise ValueError("PER requires reference phonemes")
    counts = {
        key: sum(r[key] for r in records)
        for key in ("errors", "substitutions", "insertions", "deletions")
    }
    return {
        "n_trials": len(records),
        "n_reference": tokens,
        **counts,
        "per": counts["errors"] / tokens,
    }


def paired_session_bootstrap(
    baseline: Sequence[dict],
    candidate: Sequence[dict],
    *,
    resamples: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired corpus-PER difference; resample sessions, preserving within-day dependence.

    Negative differences favor the candidate. This quantifies session sampling
    uncertainty for this participant, not participant-level clinical generalization.
    """
    summarize(baseline)
    summarize(candidate)
    if resamples < 1:
        raise ValueError("resamples must be positive")
    first = {r["trial_id"]: r for r in baseline}
    second = {r["trial_id"]: r for r in candidate}
    if first.keys() != second.keys():
        raise ValueError("paired comparison needs identical trial IDs")
    groups = {}
    for tid, record in first.items():
        other = second[tid]
        if (
            (record["reference"], record["session"]) != (other["reference"], other["session"])
            or record["n_reference"] != len(record["reference"])
            or other["n_reference"] != len(other["reference"])
        ):
            raise ValueError("paired comparison references/sessions differ")
        group = groups.setdefault(record["session"], np.zeros(3, dtype=np.int64))
        group += [record["errors"], other["errors"], record["n_reference"]]
    values = np.stack([groups[s] for s in sorted(groups)])
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(len(values), size=(resamples, len(values)))].sum(axis=1)
    differences = (sampled[:, 1] - sampled[:, 0]) / sampled[:, 2]
    total = values.sum(axis=0)
    lower, upper = np.quantile(differences, [0.025, 0.975])
    return {
        "delta_per": float((total[1] - total[0]) / total[2]),
        "ci95": [float(lower), float(upper)],
        "resamples": resamples,
        "seed": seed,
        "cluster": "session",
        "n_sessions": len(values),
    }


@torch.inference_mode()
def evaluate(
    model: PhonemeDecoder,
    dataset: CompactDataset,
    ids: Sequence[str],
    vocabulary: SessionVocabulary,
    standardizer: SessionStandardizer,
    batch_size: int = 16,
    device: str = "cpu",
) -> tuple[dict, list[dict]]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    records = []
    for start in range(0, len(ids), batch_size):
        trials = [dataset.load(tid) for tid in ids[start : start + batch_size]]
        batch = make_batch(standardizer.transform(trials), vocabulary)
        lengths = torch.as_tensor(batch.feature_lengths, device=device)
        logits = model(
            torch.as_tensor(batch.features, device=device),
            lengths,
            torch.as_tensor(batch.session_index, device=device),
        )
        for trial, hyp in zip(trials, greedy_decode(logits, lengths), strict=True):
            assert trial.phonemes is not None
            reference = trial.phonemes.tolist()
            records.append(
                {
                    "trial_id": trial.trial_id,
                    "session": trial.session,
                    "bin_ms": trial.bin_ms,
                    "reference": reference,
                    "hypothesis": hyp,
                    "n_reference": len(reference),
                    **edit_counts(reference, hyp),
                }
            )
    return summarize(records), records


def write_evaluation(directory: Path, summary: dict, records: Sequence[dict]) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
