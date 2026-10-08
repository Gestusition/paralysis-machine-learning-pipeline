"""Greedy CTC decoding and corpus PER with trial-level reporting records."""

import json
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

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
