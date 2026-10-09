"""Supplementary Dryad files: the pretrained baseline log and the published pickles.

Pickles can execute code when loaded, so :func:`safe_load_pickle` only reconstructs
builtin containers and plain NumPy arrays and rejects every other class.

Usage::

    python -m paralysis_pipeline.supplementary --source brain-to-text-25 \
        --out datasets/b2t25/supplementary

converts ``t15_personalUse.pkl`` (real-world conversation use) and ``t15_copyTask.pkl``
(online copy-task decoding) into CSV tables. The decoder logits are dropped.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pickle
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from paralysis_pipeline.split import normalize_sentence

_ALLOWED_GLOBALS = {
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "complex"),
    ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def safe_load_pickle(path: Path | str) -> object:
    """Load a pickle containing only builtin containers, scalars and NumPy arrays."""
    data = Path(path).read_bytes()
    return _RestrictedUnpickler(io.BytesIO(data)).load()


_VAL_LINE = re.compile(r"Val batch (\d+): PER \(avg\): ([0-9.]+)")
_SESSION_LINE = re.compile(r"(t15\.\d{4}\.\d{2}\.\d{2}) (val|test) PER: ([0-9.]+)")


def parse_baseline_log(path: Path | str) -> tuple[int, float, list[dict[str, object]]]:
    """Return ``(batch, average PER, per-session rows)`` for the best validation step.

    Per-session rows keep the log's own labels (``val``/``test``) as ``log_split``.
    """
    steps: list[tuple[int, float, list[dict[str, object]]]] = []
    for line in Path(path).read_text().splitlines():
        if match := _VAL_LINE.search(line):
            steps.append((int(match[1]), float(match[2]), []))
        elif (match := _SESSION_LINE.search(line)) and steps:
            steps[-1][2].append(
                {"session": match[1], "log_split": match[2], "per": float(match[3])}
            )
    if not steps:
        raise ValueError(f"{path}: no validation steps found")
    return min(steps, key=lambda step: (step[1], step[0]))


PERSONAL_USE_FILE = "t15_personalUse.pkl"
COPY_TASK_FILE = "t15_copyTask.pkl"
_SILENCE = "SIL"


def edit_distance(reference: Sequence[object], hypothesis: Sequence[object]) -> int:
    """Levenshtein distance between two token sequences."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, start=1):
        current = [i]
        for j, hyp in enumerate(hypothesis, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref != hyp)))
        previous = current
    return previous[-1]


def _require(obj: object, keys: Sequence[str], name: str) -> dict:
    if not isinstance(obj, dict) or not set(keys) <= set(obj):
        raise ValueError(f"{name}: expected a dict with keys {sorted(keys)}")
    return obj


def personal_use_tables(obj: object) -> tuple[list[dict], list[dict]]:
    """Return ``(per-day rows, per-sentence rows)`` from ``t15_personalUse.pkl``.

    Use times are in seconds; their total (~251 h) matches the >248 h reported in the paper.
    """
    data = _require(obj, ["total_use_time", "total_trial_count", "trialized_info"], "personal use")
    info = _require(
        data["trialized_info"],
        ["post_implant_day", "trial_duration", "num_words", "wpm", "correctness_rating"],
        "trialized_info",
    )
    days = [
        {
            "post_implant_day": int(day),
            "use_hours": round(float(seconds) / 3600, 3),
            "n_sentences": int(data["total_trial_count"].get(day, 0)),
        }
        for day, seconds in sorted(data["total_use_time"].items())
    ]
    columns = list(
        zip(
            *(
                info[k]
                for k in [
                    "post_implant_day",
                    "trial_duration",
                    "num_words",
                    "wpm",
                    "correctness_rating",
                ]
            ),
            strict=True,
        )
    )
    sentences = [
        {
            "post_implant_day": int(day),
            "duration_s": round(float(duration), 3),
            "n_words": int(words),
            "wpm": "" if not math.isfinite(float(wpm)) else round(float(wpm), 2),
            "correctness_rating": str(rating),
        }
        for day, duration, words, wpm, rating in columns
    ]
    return days, sentences


def copy_task_rows(obj: object) -> list[dict]:
    """Per-sentence online decoding results with word and phoneme error counts."""
    keys = [
        "post_implant_day",
        "vocab_size",
        "speech_duration_s",
        "cue_sentence",
        "decoded_sentence",
        "cue_sentence_phonemes",
        "decoded_phonemes_raw",
    ]
    data = _require(obj, keys, "copy task")
    rows = []
    for day, vocab, duration, cue, decoded, cue_ph, dec_ph in zip(
        *(data[k] for k in keys), strict=True
    ):
        cue_words = normalize_sentence(str(cue)).split()
        cue_phonemes = [p for p in cue_ph if p != _SILENCE]
        rows.append(
            {
                "post_implant_day": int(day),
                "vocab_size": int(vocab),
                "speech_duration_s": round(float(duration), 3),
                "n_words": len(cue_words),
                "word_errors": edit_distance(cue_words, normalize_sentence(str(decoded)).split()),
                "n_phonemes": len(cue_phonemes),
                "phoneme_errors": edit_distance(cue_phonemes, [p for p in dec_ph if p != _SILENCE]),
                "cue_sentence": str(cue),
                "decoded_sentence": str(decoded),
            }
        )
    return rows


def copy_task_days(rows: Sequence[dict]) -> list[dict]:
    """Aggregate word and phoneme error rates per (post-implant day, vocabulary size)."""
    groups: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["post_implant_day"], row["vocab_size"])].append(row)
    return [
        {
            "post_implant_day": day,
            "vocab_size": vocab,
            "n_sentences": len(items),
            "wer": round(
                sum(r["word_errors"] for r in items) / sum(r["n_words"] for r in items), 4
            ),
            "per": round(
                sum(r["phoneme_errors"] for r in items) / sum(r["n_phonemes"] for r in items), 4
            ),
        }
        for (day, vocab), items in sorted(groups.items())
    ]


def _write(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_sources(source: Path, manifest: Path) -> None:
    """Verify both pinned publisher inputs before unpickling or writing any tables."""
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if len(files) != 2 or {f["name"] for f in files} != {PERSONAL_USE_FILE, COPY_TASK_FILE}:
        raise ValueError("supplementary manifest must pin both source files exactly once")
    for entry in files:
        path = source / entry["name"]
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"{entry['name']}: source size differs from pinned publisher file")
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != entry["sha256"]:
            raise ValueError(f"{entry['name']}: source SHA-256 differs from pinned publisher file")


def export(source: Path, out: Path, *, manifest: Path | None = None) -> dict[str, int]:
    """Convert the two Dryad pickles in ``source`` into CSV tables in ``out``."""
    if manifest is not None:
        verify_sources(source, manifest)
    out.mkdir(parents=True, exist_ok=True)
    days, sentences = personal_use_tables(safe_load_pickle(source / PERSONAL_USE_FILE))
    copy_rows = copy_task_rows(safe_load_pickle(source / COPY_TASK_FILE))
    tables = {
        "personal_use_days.csv": days,
        "personal_use_sentences.csv": sentences,
        "copy_task_online.csv": copy_rows,
        "copy_task_online_days.csv": copy_task_days(copy_rows),
    }
    for name, rows in tables.items():
        _write(out / name, rows)
    return {name: len(rows) for name, rows in tables.items()}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert Dryad supplementary pickles to CSV")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="verify pinned source hashes before loading")
    args = parser.parse_args(argv)
    print(export(args.source, args.out, manifest=args.manifest))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
