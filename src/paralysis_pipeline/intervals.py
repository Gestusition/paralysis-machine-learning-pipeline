"""Single-model 95% bootstrap intervals for corpus error rates from frozen decoder outputs.

Usage::

    python -m paralysis_pipeline.intervals artifacts/tomris-hybrid-test/decode-A1/decoded.jsonl

Reads Tomris-Hybrid ``decoded.jsonl`` records and resamples either trials or whole test
sessions (days) with replacement, recomputing corpus PER and WER as total errors over
total reference tokens in each resample. Session resampling keeps within-day dependence
and is the more conservative interval. Both describe sampling uncertainty of this one
participant's test days for a single trained seed; they do not cover seed-to-seed
training variance or participant-level generalization. No model is retrained.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

CLUSTERS = ("trial", "session")
METRICS = {
    # name: (error count key, reference sequence key)
    "system_per": ("system_errors", "reference"),
    "wer": ("word_errors", "reference_words"),
    "per": ("errors", "reference"),  # greedy predictions.jsonl from evaluate/hybrid_train
}
DECODED_METRICS = ("system_per", "wer")


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records or len({r["trial_id"] for r in records}) != len(records):
        raise ValueError("decoded records need nonempty, unique trial IDs")
    return records


def _counts(records: Sequence[dict], metric: str) -> np.ndarray:
    errors_key, reference_key = METRICS[metric]
    counts = np.empty((len(records), 2), dtype=np.int64)
    for row, record in zip(counts, records, strict=True):
        errors, tokens = record[errors_key], len(record[reference_key])
        if errors < 0 or not tokens:
            raise ValueError(f"{record['trial_id']}: invalid {metric} counts")
        row[:] = errors, tokens
    return counts


def bootstrap_interval(
    records: Sequence[dict],
    metric: str = "system_per",
    cluster: str = "session",
    *,
    resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Percentile bootstrap interval for a corpus error rate (errors / reference tokens)."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {tuple(METRICS)}")
    if cluster not in CLUSTERS:
        raise ValueError(f"cluster must be one of {CLUSTERS}")
    if resamples < 1 or not 0 < level < 1:
        raise ValueError("resamples must be positive and level in (0, 1)")
    counts = _counts(records, metric)
    if cluster == "session":
        sessions = sorted({r["session"] for r in records})
        index = {s: i for i, s in enumerate(sessions)}
        units = np.zeros((len(sessions), 2), dtype=np.int64)
        np.add.at(units, [index[r["session"]] for r in records], counts)
    else:
        units = counts
    if len(units) < 2:
        raise ValueError(f"{cluster} bootstrap needs at least two {cluster}s")
    rng = np.random.default_rng(seed)
    totals = np.zeros((resamples, 2), dtype=np.int64)
    # Chunk the draws so trial-level resampling stays within modest memory.
    chunk = max(1, 2_000_000 // len(units))
    for start in range(0, resamples, chunk):
        stop = min(resamples, start + chunk)
        draws = rng.integers(len(units), size=(stop - start, len(units)))
        totals[start:stop] = units[draws].sum(axis=1)
    rates = totals[:, 0] / totals[:, 1]
    tail = (1 - level) / 2
    lower, upper = np.quantile(rates, [tail, 1 - tail])
    overall = units.sum(axis=0)
    return {
        "metric": metric,
        "estimate": float(overall[0] / overall[1]),
        "ci": [float(lower), float(upper)],
        "level": level,
        "cluster": cluster,
        "n_units": len(units),
        "resamples": resamples,
        "seed": seed,
    }


def summarize_intervals(
    records: Sequence[dict],
    *,
    metrics: Sequence[str] = DECODED_METRICS,
    resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    return {
        "n_trials": len(records),
        "n_sessions": len({r["session"] for r in records}),
        "intervals": [
            bootstrap_interval(records, metric, cluster, resamples=resamples, seed=seed)
            for metric in metrics
            for cluster in CLUSTERS
        ],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("decoded", type=Path, help="decoded.jsonl from decode_eval")
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="also write the summary JSON here")
    args = parser.parse_args(argv)
    summary = {"source": args.decoded.as_posix()} | summarize_intervals(
        load_records(args.decoded), resamples=args.resamples, seed=args.seed
    )
    text = json.dumps(summary, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":  # pragma: no cover
    main()
