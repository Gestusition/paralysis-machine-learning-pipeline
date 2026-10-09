"""Build a separate block-stratified recording-date scope without changing Davut's data."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

from paralysis_pipeline.data import session_date
from paralysis_pipeline.split import TrialRef, assign_standard, check_no_leakage, normalize_sentence


def build_scope(
    metadata: Path,
    out: Path,
    minimum: str = "2025-01-01",
    seed: int = 20261009,
    val_fraction: float = 0.15,
) -> dict:
    cutoff = date.fromisoformat(minimum)
    if cutoff.year < 2025:
        raise ValueError("approved scopes require recordings from 2025 or later")
    with metadata.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    refs = []
    for row in rows:
        if date.fromisoformat(row["date"]) != session_date(row["session"]):
            raise ValueError("recording date differs from session date")
        refs.append(
            TrialRef(
                row["trial_id"],
                row["session"],
                int(row["block"]),
                row["source_split"],
                row["sentence"],
            )
        )
    sessions = sorted({r.session for r in refs if session_date(r.session) >= cutoff})
    if not sessions:
        raise ValueError("no eligible recordings")
    assignment = {r.trial_id: "excluded" for r in refs}
    for offset, session in enumerate(sessions):
        local = [r for r in refs if r.session == session]
        assignment.update(assign_standard(local, fraction=val_fraction, seed=seed + offset))
    # Per-day block allocation must also remove cross-day sentence overlaps.
    for held_out, against in (("val", {"train"}), ("test", {"train", "val"})):
        sentences = {
            normalize_sentence(r.sentence) for r in refs if assignment[r.trial_id] in against
        }
        for ref in refs:
            if (
                assignment[ref.trial_id] == held_out
                and normalize_sentence(ref.sentence) in sentences
            ):
                assignment[ref.trial_id] = "excluded"
    check_no_leakage(refs, assignment, "standard")
    counts = Counter(assignment[r.trial_id] for r in refs if r.session in sessions)
    if any(not counts[p] for p in ("train", "val", "test")):
        raise ValueError("recording scope needs nonempty train, val and test partitions")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "splits.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=["trial_id", "split_standard", "split_chronological"]
        )
        writer.writeheader()
        writer.writerows(
            {
                "trial_id": r.trial_id,
                "split_standard": assignment[r.trial_id],
                "split_chronological": "unused",
            }
            for r in refs
        )
    with metadata.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "recording_min_date": minimum,
        "sessions": sessions,
        "seed": seed,
        "val_fraction": val_fraction,
        "protocol": "standard",
        "metadata_sha256": digest,
        "counts": dict(counts),
        "per_session": {
            s: dict(Counter(assignment[r.trial_id] for r in refs if r.session == s))
            for s in sessions
        },
        "method": "per-session block allocation; cross-session sentence exclusion",
    }
    (out / "scope.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=Path("datasets/b2t25/metadata/trials.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-date", default="2025-01-01")
    parser.add_argument("--seed", type=int, default=20261009)
    args = parser.parse_args(argv)
    print(json.dumps(build_scope(args.metadata, args.out, args.min_date, args.seed), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
