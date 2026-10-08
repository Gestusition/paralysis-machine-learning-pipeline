"""Build the team dataset folder from the raw Dryad download.

Usage::

    python -m paralysis_pipeline.build --raw-root brain-to-text-25 --out datasets/b2t25

Writes, below ``--out``:

* ``full/`` (git-ignored, published as a release asset): every labelled trial in the
  compact format, one ``t15.<date>.h5`` file per session.
* ``native_20ms/`` (git-ignored, release asset): the official val trials (our test
  candidates) at the original 20 ms resolution, for running the pretrained baseline.
* ``mini/``: copies of a few compact session files for quick development.
* ``metadata/``: trial, session, block, feature-layout and phoneme tables and the
  pretrained baseline's per-session error rates.
* ``splits/splits.csv``: the standard and chronological split assignment of each trial.
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

import h5py

from paralysis_pipeline import data, split, supplementary

DEFAULT_BIN_FACTOR = 4
DEFAULT_SCALE = 10.0
DEFAULT_MINI_SESSIONS = ("t15.2023.08.13", "t15.2024.03.08", "t15.2025.03.14")
TRIAL_COLUMNS = (
    "trial_id",
    "session",
    "date",
    "post_implant_day",
    "block",
    "trial",
    "source_split",
    "corpus",
    "n_raw_steps",
    "duration_s",
    "n_phonemes",
    "n_words",
    "sentence",
    "phonemes",
    "n_bins",
    "ctc_min_bins",
    "clipped_values",
    "max_quant_error",
)
REPORT_COLUMNS = (
    "session",
    "n_trials",
    "bin_ms",
    "clipped_values",
    "max_quant_error",
    "min_bins_per_ctc_frame",
    "max_feasible_stride",
    "infeasible_at_stride_2",
    "infeasible_at_stride_4",
)


def write_csv(path: Path, rows: Sequence[dict[str, object]], columns: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_block_corpora(path: Path) -> dict[tuple[str, int], str]:
    """Map ``(YYYY-MM-DD, block)`` to the sentence corpus from the dataset description CSV."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        return {
            (row["Date"].strip(), int(row["Block number"])): row["Corpus"].strip()
            for row in csv.DictReader(file)
        }


def trial_row(
    trial: data.Trial,
    corpora: dict[tuple[str, int], str],
    bin_factor: int = DEFAULT_BIN_FACTOR,
    scale: float = DEFAULT_SCALE,
) -> dict[str, object]:
    day = data.session_date(trial.session)
    clipped, max_error = data.compaction_error(trial.features, bin_factor, scale)
    sentence = trial.sentence or ""
    phonemes = trial.phonemes if trial.phonemes is not None else []
    return {
        "trial_id": trial.trial_id,
        "session": trial.session,
        "date": day.isoformat(),
        "post_implant_day": data.post_implant_day(trial.session),
        "block": trial.block,
        "trial": trial.trial,
        "source_split": trial.source_split,
        "corpus": corpora.get((day.isoformat(), trial.block), ""),
        "n_raw_steps": trial.n_raw_steps,
        "duration_s": round((trial.n_raw_steps or 0) * data.RAW_BIN_MS / 1000, 2),
        "n_phonemes": len(phonemes),
        "n_words": len(sentence.split()),
        "sentence": sentence,
        "phonemes": data.phonemes_to_text(phonemes),
        "n_bins": -(-trial.features.shape[0] // bin_factor),
        "ctc_min_bins": data.ctc_min_frames(phonemes),
        "clipped_values": clipped,
        "max_quant_error": round(max_error, 4),
    }


def count_test_trials(raw_root: Path) -> Counter[str]:
    """Count unlabelled official test trials per session without loading features."""
    counts: Counter[str] = Counter()
    for path in data.raw_files(raw_root, ["test"]):
        with h5py.File(path, "r") as file:
            counts[path.parent.name] = len(file)
    return counts


def compaction_report(
    trial_rows: Sequence[dict[str, object]], bin_ms: int
) -> list[dict[str, object]]:
    """Per-session clipping, quantisation error and CTC length headroom at ``bin_ms``.

    ``max_feasible_stride`` is the largest integer time stride a model can apply to the
    compact inputs while every labelled trial still has enough CTC frames
    (``ceil(n_bins / stride) >= ctc_min_bins``).
    """
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in trial_rows:
        grouped[str(row["session"])].append(row)
    rows = []
    for session in sorted(grouped):
        items = grouped[session]
        lengths = [(int(r["n_bins"]), int(r["ctc_min_bins"])) for r in items]
        ratio = min(n / m for n, m in lengths)
        strides = [data.max_ctc_stride(n, m) for n, m in lengths]
        rows.append(
            {
                "session": session,
                "n_trials": len(items),
                "bin_ms": bin_ms,
                "clipped_values": sum(int(r["clipped_values"]) for r in items),
                "max_quant_error": max(float(r["max_quant_error"]) for r in items),
                "min_bins_per_ctc_frame": round(ratio, 3),
                "max_feasible_stride": min(strides),
                "infeasible_at_stride_2": sum(s < 2 for s in strides),
                "infeasible_at_stride_4": sum(s < 4 for s in strides),
            }
        )
    return rows


def session_rows(
    trial_rows: Sequence[dict[str, object]], test_counts: Counter[str]
) -> list[dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in trial_rows:
        grouped[str(row["session"])].append(row)
    rows = []
    for session in sorted(grouped):
        items = grouped[session]
        sources = Counter(str(r["source_split"]) for r in items)
        rows.append(
            {
                "session": session,
                "date": items[0]["date"],
                "post_implant_day": items[0]["post_implant_day"],
                "n_train": sources["train"],
                "n_val": sources["val"],
                "n_test_unlabelled": test_counts[session],
                "n_blocks": len({r["block"] for r in items}),
                "corpora": ";".join(sorted({str(r["corpus"]) for r in items if r["corpus"]})),
                "speech_minutes": round(sum(float(r["duration_s"]) for r in items) / 60, 1),
            }
        )
    return rows


def build(
    raw_root: Path,
    out: Path,
    blocks_csv: Path,
    baseline_dir: Path | None = None,
    *,
    bin_factor: int = DEFAULT_BIN_FACTOR,
    scale: float = DEFAULT_SCALE,
    mini_sessions: Sequence[str] = DEFAULT_MINI_SESSIONS,
) -> dict[str, int]:
    corpora = read_block_corpora(blocks_csv)
    full = out / "full"
    trial_rows: list[dict[str, object]] = []
    refs: list[split.TrialRef] = []
    for session, trials in data.iter_raw_sessions(raw_root, ["train", "val"]):
        data.write_compact_session(
            trials, full / f"{session}.h5", bin_factor=bin_factor, scale=scale
        )
        held_out = [t for t in trials if t.source_split == "val"]
        if held_out:
            data.write_compact_session(
                held_out, out / "native_20ms" / f"{session}.h5", bin_factor=1, scale=scale
            )
        trial_rows.extend(trial_row(t, corpora, bin_factor, scale) for t in trials)
        refs.extend(split.TrialRef.from_trial(t) for t in trials)

    metadata = out / "metadata"
    write_csv(metadata / "trials.csv", trial_rows, TRIAL_COLUMNS)
    write_csv(
        metadata / "compaction_report.csv",
        compaction_report(trial_rows, data.RAW_BIN_MS * bin_factor),
        REPORT_COLUMNS,
    )
    sessions = session_rows(trial_rows, count_test_trials(raw_root))
    write_csv(metadata / "sessions.csv", sessions, sessions[0].keys())
    if blocks_csv.resolve() != (metadata / "blocks.csv").resolve():
        shutil.copyfile(blocks_csv, metadata / "blocks.csv")
    layout = data.feature_layout()
    write_csv(metadata / "feature_layout.csv", layout, layout[0].keys())
    write_csv(
        metadata / "phonemes.csv",
        [{"class_id": i, "phoneme": p} for i, p in enumerate(data.PHONEMES)],
        ("class_id", "phoneme"),
    )

    splits = split.split_table(refs)
    write_csv(out / "splits" / "splits.csv", splits, splits[0].keys())

    mini = out / "mini"
    mini.mkdir(parents=True, exist_ok=True)
    for session in mini_sessions:
        shutil.copyfile(full / f"{session}.h5", mini / f"{session}.h5")

    if baseline_dir is not None:
        batch, per, rows = supplementary.parse_baseline_log(baseline_dir / "training_log")
        for row in rows:
            row["best_val_batch"] = batch
            row["avg_val_per"] = per
        write_csv(
            metadata / "baseline_per_session.csv",
            rows,
            ("session", "log_split", "per", "best_val_batch", "avg_val_per"),
        )
        (out / "baseline").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(baseline_dir / "checkpoint" / "args.yaml", out / "baseline" / "args.yaml")

    return dict(Counter(row["split_standard"] for row in splits)) | {"trials": len(trial_rows)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--raw-root", type=Path, required=True, help="hdf5_data_final folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--blocks-csv", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--bin-factor", type=int, default=DEFAULT_BIN_FACTOR)
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument("--mini-sessions", nargs="*", default=list(DEFAULT_MINI_SESSIONS))
    args = parser.parse_args(argv)
    summary = build(
        args.raw_root,
        args.out,
        args.blocks_csv,
        args.baseline_dir,
        bin_factor=args.bin_factor,
        scale=args.scale,
        mini_sessions=args.mini_sessions,
    )
    print(summary)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
