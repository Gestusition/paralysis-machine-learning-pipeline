"""System PER/WER from saved log-posteriors: beam, lexicon + LM decoding and ensembles.

Input is one or more ``hybrid_train evaluate`` directories (``predictions.jsonl`` and
``log_probs.npz``) of the *same* split and track. Several directories form an ensemble:
log-posteriors are averaged frame by frame and renormalized, with no member selection.

Validation tunes the blank penalty, LM weight and word bonus on a fixed subset and then
scores all validation trials. The test split never tunes: it reads frozen settings from
a validation ``metrics.json``. LM text is built from training sentences (plus optional
external text files) after removing every exact normalized val/test sentence.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cmudict
import numpy as np

from paralysis_pipeline.data import BLANK_ID
from paralysis_pipeline.decode import (
    Lexicon,
    NGramLM,
    filter_heldout,
    lexicon_beam_search,
    log_softmax,
    prefix_beam_search,
)
from paralysis_pipeline.evaluate import edit_counts
from paralysis_pipeline.hybrid_train import verify_frozen_plan

GRID = {
    "blank_penalty": (0.0, 0.5, 1.0, 1.5),
    "lm_weight": (0.3, 0.6, 1.0, 1.5),
    "word_bonus": (0.0, 1.0, 2.0),
}


def _greedy_collapse(log_probs: np.ndarray) -> list[int]:
    """CTC greedy collapse of a single trial's (time, classes) log-posteriors."""
    collapsed: list[int] = []
    previous = -1
    for token in log_probs.argmax(-1).tolist():
        if token != previous and token != BLANK_ID:
            collapsed.append(token)
        previous = token
    return collapsed


def load_runs(directories: Sequence[Path]) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Records of the first run and ensemble-averaged log-posteriors per trial."""
    if not directories:
        raise ValueError("pass at least one evaluation directory")
    records, members = None, []
    for directory in directories:
        with (directory / "predictions.jsonl").open(encoding="utf-8") as file:
            rows = [json.loads(line) for line in file]
        with np.load(directory / "log_probs.npz") as archive:
            posteriors = {k: archive[k] for k in archive.files}
        if records is None:
            records = rows
        elif [(r["trial_id"], r["reference"]) for r in rows] != [
            (r["trial_id"], r["reference"]) for r in records
        ]:
            raise ValueError("ensemble members must cover identical trials and references")
        if {r.get("track") for r in rows} != {records[0].get("track")}:
            raise ValueError("ensemble members must share one evaluation track")
        if set(posteriors) != {r["trial_id"] for r in rows}:
            raise ValueError(f"{directory}: log_probs.npz does not match predictions.jsonl")
        members.append(posteriors)
    assert records is not None
    averaged = {}
    out_records = []
    for record in records:
        tid = record["trial_id"]
        stack = [m[tid] for m in members]
        if len({a.shape for a in stack}) != 1:
            raise ValueError(f"{tid}: ensemble members have different frame counts")
        averaged[tid] = log_softmax(np.mean(stack, axis=0))
        if len(members) > 1:
            hyp = _greedy_collapse(averaged[tid])
            counts = edit_counts(record["reference"], hyp)
            out_records.append(record | {"hypothesis": hyp, **counts})
        else:
            out_records.append(record)
    return out_records, averaged


def read_tables(metadata: Path, splits: Path) -> tuple[dict[str, str], dict[str, str]]:
    with metadata.open(newline="", encoding="utf-8") as file:
        sentences = {r["trial_id"]: r["sentence"] for r in csv.DictReader(file)}
    with splits.open(newline="", encoding="utf-8") as file:
        assignment = {r["trial_id"]: r["split_standard"] for r in csv.DictReader(file)}
    return sentences, assignment


def build_language_model(
    sentences: dict[str, str],
    assignment: dict[str, str],
    extra_text: Sequence[Path] = (),
    *,
    order: int = 3,
    overrides: dict | None = None,
    lexicon_source: dict | None = None,
) -> tuple[Lexicon, NGramLM, dict]:
    """Leak-filtered LM text -> (lexicon, LM, provenance)."""
    text = [s for t, s in sentences.items() if assignment.get(t) == "train"]
    for path in extra_text:
        text += path.read_text(encoding="utf-8").splitlines()
    heldout = [s for t, s in sentences.items() if assignment.get(t) in ("val", "test")]
    kept, report = filter_heldout(text, heldout)
    lm = NGramLM(order).fit(kept)
    words = {w for sentence in kept for w in sentence}
    lexicon = Lexicon.build(words, lexicon_source or cmudict.dict(), overrides)
    report |= {
        "lm_order": order,
        "lexicon_words": len(lexicon),
        "lexicon_sha256": lexicon.digest(),
        "extra_text": [
            {"file": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in extra_text
        ],
    }
    return lexicon, lm, report


_STATE: dict = {}


def _init(lexicon: Lexicon, lm: NGramLM) -> None:
    _STATE["lexicon"], _STATE["lm"] = lexicon, lm


def _init_file(path: Path, overrides: dict | None) -> None:  # pragma: no cover - subprocess
    from paralysis_pipeline.lm_text import load_model

    lexicon, lm, _ = load_model(path, overrides=overrides)
    _init(lexicon, lm)


def _decode_one(job: tuple[np.ndarray, dict]) -> tuple[list[int], list[int], list[str]]:
    log_probs, settings = job
    beam = prefix_beam_search(log_probs, blank_penalty=settings["blank_penalty"])
    system = lexicon_beam_search(
        log_probs,
        _STATE["lexicon"],
        _STATE["lm"],
        blank_penalty=settings["blank_penalty"],
        lm_weight=settings["lm_weight"],
        word_bonus=settings["word_bonus"],
    )
    return beam, list(system.phonemes), list(system.words)


def score(
    records: Sequence[dict],
    posteriors: dict[str, np.ndarray],
    sentences: dict[str, str],
    lexicon: Lexicon,
    lm: NGramLM,
    settings: dict,
    *,
    workers: int = 1,
    lm_file: Path | None = None,
    overrides: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Greedy (stored), beam (D1) and lexicon + LM (D2) corpus metrics.

    With ``lm_file`` each worker loads the saved LM itself instead of receiving a pickled
    copy, which keeps peak memory near one LM per worker.
    """
    jobs = [(posteriors[r["trial_id"]], settings) for r in records]
    if workers > 1:
        init, init_args = (_init_file, (lm_file, overrides)) if lm_file else (_init, (lexicon, lm))
        with ProcessPoolExecutor(workers, initializer=init, initargs=init_args) as pool:
            outputs = list(pool.map(_decode_one, jobs, chunksize=8))
    else:
        _init(lexicon, lm)
        outputs = [_decode_one(job) for job in jobs]
    totals = dict.fromkeys(("tokens", "greedy", "beam", "system", "words", "word_errors"), 0)
    rows = []
    for record, (beam, system, words) in zip(records, outputs, strict=True):
        reference = record["reference"]
        reference_words = sentences[record["trial_id"]].split()
        beam_counts = edit_counts(reference, beam)
        system_counts = edit_counts(reference, system)
        word_counts = edit_counts(reference_words, words)
        totals["tokens"] += len(reference)
        totals["greedy"] += record["errors"]
        totals["beam"] += beam_counts["errors"]
        totals["system"] += system_counts["errors"]
        totals["words"] += len(reference_words)
        totals["word_errors"] += word_counts["errors"]
        rows.append(
            {
                "trial_id": record["trial_id"],
                "session": record["session"],
                "reference": reference,
                "beam": beam,
                "system": system,
                "words": words,
                "reference_words": reference_words,
                "system_errors": system_counts["errors"],
                "word_errors": word_counts["errors"],
            }
        )
    if not totals["tokens"]:
        raise ValueError("no reference phonemes to score")
    metrics = {
        "n_trials": len(records),
        "n_reference": totals["tokens"],
        "neural_per": totals["greedy"] / totals["tokens"],
        "beam_per": totals["beam"] / totals["tokens"],
        "system_per": totals["system"] / totals["tokens"],
        "wer": totals["word_errors"] / max(1, totals["words"]),
        "settings": dict(settings),
    }
    return metrics, rows


def tune(
    records: Sequence[dict],
    posteriors: dict[str, np.ndarray],
    sentences: dict[str, str],
    lexicon: Lexicon,
    lm: NGramLM,
    *,
    grid: dict = GRID,
    every: int = 4,
    workers: int = 1,
    log=print,
    lm_file: Path | None = None,
    overrides: dict | None = None,
) -> tuple[dict, list[dict]]:
    """Grid search on every ``every``-th validation trial; lowest system PER wins.

    Ties break toward the earlier grid point, so the result is deterministic.
    """
    subset = list(records[::every])
    trials = []
    names = list(grid)
    for values in itertools.product(*(grid[n] for n in names)):
        settings = dict(zip(names, values, strict=True))
        metrics, _ = score(
            subset, posteriors, sentences, lexicon, lm, settings,
            workers=workers, lm_file=lm_file, overrides=overrides,
        )  # fmt: skip
        trials.append(metrics)
        log(json.dumps({k: metrics[k] for k in ("settings", "system_per", "beam_per", "wer")}))
    best = min(trials, key=lambda m: m["system_per"])
    return best["settings"], trials


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wiring
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--metadata", type=Path, default=Path("datasets/voice2026/metadata/trials.csv")
    )
    parser.add_argument("--splits", type=Path, default=Path("datasets/voice2026/splits/splits.csv"))
    parser.add_argument(
        "--overrides", type=Path, default=Path("datasets/voice2026/cue-corrections.json")
    )
    parser.add_argument("--lm-text", type=Path, nargs="*", default=[])
    parser.add_argument("--lm-model", type=Path, help="saved LM file from lm_text build")
    parser.add_argument("--order", type=int, default=3)
    parser.add_argument("--settings-from", type=Path, help="validation metrics.json (test only)")
    parser.add_argument("--workers", type=int, default=4)
    for name, values in GRID.items():
        flag = "--" + name.replace("_", "-")
        parser.add_argument(flag, type=float, nargs="+", default=list(values),
                            help=f"validation grid for {name}")  # fmt: skip
    parser.add_argument("--plan", type=Path, default=Path("experiments/tomris-hybrid-2026.json"))
    args = parser.parse_args(argv)  # fmt: skip
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a fresh output directory")
    if args.split == "test":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        try:
            verify_frozen_plan(plan)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        if args.settings_from is None:
            raise SystemExit("test decoding needs --settings-from validation")
    records, posteriors = load_runs(args.runs)
    sentences, assignment = read_tables(args.metadata, args.splits)
    if {assignment.get(r["trial_id"]) for r in records} != {args.split}:
        raise SystemExit(f"evaluation directories do not hold {args.split} trials only")
    corrections = json.loads(args.overrides.read_text(encoding="utf-8"))
    overrides = corrections.get("pronunciations", {})
    if args.lm_model:
        from paralysis_pipeline.lm_text import load_model

        lexicon, lm, provenance = load_model(args.lm_model, overrides=overrides)
    else:
        lexicon, lm, provenance = build_language_model(
            sentences, assignment, args.lm_text, order=args.order, overrides=overrides
        )
    print(json.dumps(provenance, indent=2))
    tuning = None
    if args.split == "val":
        grid = {name: tuple(getattr(args, name)) for name in GRID}
        settings, tuning = tune(
            records, posteriors, sentences, lexicon, lm, grid=grid, workers=args.workers,
            lm_file=args.lm_model, overrides=overrides,
        )  # fmt: skip
    else:
        settings = json.loads(args.settings_from.read_text(encoding="utf-8"))["settings"]
    metrics, rows = score(
        records, posteriors, sentences, lexicon, lm, settings, workers=args.workers,
        lm_file=args.lm_model, overrides=overrides,
    )  # fmt: skip
    metrics |= {
        "split": args.split,
        "track": records[0].get("track"),
        "runs": [str(r) for r in args.runs],
        "success": 1 - metrics["system_per"],
        "language_model": provenance,
    }
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if tuning is not None:
        (args.out / "tuning.json").write_text(json.dumps(tuning, indent=2) + "\n", encoding="utf-8")
    with (args.out / "decoded.jsonl").open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "language_model"}, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
