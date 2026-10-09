"""Inspect date-audited related dataset metadata and verify an optional source archive."""

import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path


def load_catalog(path: Path) -> dict:
    catalog = json.loads(path.read_text(encoding="utf-8"))
    minimum_year = catalog.get("publication_min_year")
    if (
        minimum_year is not None
        and date.fromisoformat(catalog["publication_date"]).year < minimum_year
    ):
        raise ValueError("related dataset violates publication-year policy")
    minimum_date = catalog.get("recording_min_date")
    cutoff = date.fromisoformat(minimum_date) if minimum_date is not None else None
    rows = []
    with (path.parent / catalog["sessions_csv"]).open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            recording = date.fromisoformat(row["recording_date"])
            session_date = date.fromisoformat(row["session"].split(".", 1)[1].replace(".", "-"))
            if (cutoff is not None and recording < cutoff) or recording != session_date:
                raise ValueError("related session violates declared recording scope")
            row["n_trials"] = int(row["n_trials"])
            if row["n_trials"] < 1:
                raise ValueError("related session needs positive trial count")
            rows.append(row)
    if not rows or len({r["session"] for r in rows}) != len(rows):
        raise ValueError("related catalog needs unique nonempty sessions")
    return catalog | {"sessions": rows, "n_trials": sum(r["n_trials"] for r in rows)}


def verify_archive(path: Path, asset: dict) -> None:
    if path.stat().st_size != asset["size"]:
        raise ValueError("related archive size mismatch")
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != asset["sha256"]:
        raise ValueError("related archive SHA-256 mismatch")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args(argv)
    catalog = load_catalog(args.catalog)
    if args.archive is not None:
        verify_archive(args.archive, catalog["asset"])
        catalog["archive_verified"] = True
    print(json.dumps(catalog, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
