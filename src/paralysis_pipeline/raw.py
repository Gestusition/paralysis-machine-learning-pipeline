"""Verify the pinned Dryad float archive and extract labelled HDF5 sessions only.

The browser download flow and the existing compact installation are independent.
This command never downloads or replaces the existing compact dataset.
"""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from paralysis_pipeline.data import session_date


def prepare_raw(archive: Path, out: Path, manifest: Path) -> dict:
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if archive.stat().st_size != source["size"]:
        raise ValueError("raw archive size differs from pinned Dryad source")
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != source["sha256"]:
        raise ValueError("raw archive SHA-256 differs from pinned Dryad source")
    if out.exists():
        raise FileExistsError("raw output already exists; choose a fresh directory")
    with zipfile.ZipFile(archive) as zipped:
        selected = {}
        for entry in zipped.infolist():
            path = PurePosixPath(entry.filename)
            if "__MACOSX" in path.parts or path.name not in ("data_train.hdf5", "data_val.hdf5"):
                continue
            session = path.parent.name
            session_date(session)
            destination = out / session / path.name
            if destination in selected:
                raise ValueError("duplicate labelled raw file in archive")
            selected[destination] = entry
        if not selected:
            raise ValueError("archive contains no labelled raw sessions")
        out.mkdir(parents=True)
        files = []
        for destination, entry in selected.items():
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial = destination.with_suffix(".part")
            with zipped.open(entry) as source_file, partial.open("wb") as target:
                shutil.copyfileobj(source_file, target, length=1024 * 1024)
            partial.replace(destination)
            files.append(str(destination.relative_to(out)))
    result = {"archive_sha256": digest, "n_files": len(files), "files": sorted(files)}
    (out / "source.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/raw-source.json"))
    args = parser.parse_args(argv)
    print(json.dumps(prepare_raw(args.archive, args.out, args.manifest), indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
