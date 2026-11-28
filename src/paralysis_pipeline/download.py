"""Download, verify and prepare the pinned 2026 T15 neural archive from Dryad.

Usage (from the repository root)::

    python -m paralysis_pipeline.download --dir artifacts --prepare artifacts/voice-source

The file id, size and SHA-256 digest come from the version-controlled
``datasets/voice2026/source.json``, never from what the server currently reports.

How it behaves:

* ``t15_neural_data.zip`` streams from the public Dryad API to ``<name>.part``. It is
  renamed into place only after its size and SHA-256 match the pinned record.
* An interrupted download keeps its ``.part`` file. A rerun resumes from it when the
  server honours HTTP range requests, and otherwise restarts. A file with an excess size
  or the wrong digest is deleted and never used.
* A complete archive already in place is re-hashed and reused; a mismatching one is
  deleted and downloaded again.
* With ``--prepare OUT`` the verified archive goes through ``voice.prepare`` into a fresh
  directory, and the prepared session files, trial metadata and split table must equal
  the frozen digests in ``source.json``. Any difference is an error.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

DEFAULT_SOURCE = Path("datasets/voice2026/source.json")
DEFAULT_MANIFEST = Path("datasets/voice2026/manifest.json")
DEFAULT_OVERRIDES = Path("datasets/voice2026/cue-corrections.json")
DRYAD_API = "https://datadryad.org/api/v2"
CHUNK_SIZE = 1 << 20
USER_AGENT = "paralysis-pipeline-downloader"
TOKEN_ENV = "DRYAD_TOKEN"
UNAUTHORIZED_HINT = (
    "Dryad API downloads need an API token: create API credentials in your Dryad account, "
    f"export the bearer token as {TOKEN_ENV} and rerun, or download t15_neural_data.zip in a "
    "browser from the dataset page into --dir and rerun (the file is then verified and reused)"
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DownloadError(RuntimeError):
    """Raised when the archive cannot be downloaded, verified or prepared."""


@dataclass(frozen=True)
class Asset:
    name: str
    file_id: int
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{DRYAD_API}/files/{self.file_id}/download"


def load_asset(path: Path) -> Asset:
    """Read and validate the pinned Dryad asset record."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))["asset"]
        asset = Asset(
            str(record["file"]),
            int(record["file_id"]),
            int(record["size"]),
            str(record["sha256"]).lower(),
        )
        metadata_url = str(record["metadata_url"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DownloadError(f"invalid source record {path}: {error}") from error
    if (
        not asset.name.endswith(".zip")
        or Path(asset.name).name != asset.name
        or asset.file_id <= 0
        or asset.size <= 0
        or not _SHA256.match(asset.sha256)
        or metadata_url != f"{DRYAD_API}/files/{asset.file_id}"
    ):
        raise DownloadError(f"invalid source record {path}: unexpected asset fields")
    return asset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


class Response(Protocol):
    status: int

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...


Opener = Callable[[Asset, int], Response]


def dryad_open(asset: Asset, offset: int) -> Response:
    """Open the Dryad download (following its storage redirect) at ``offset``.

    A bearer token from ``DRYAD_TOKEN`` is sent to Dryad only: it is an unredirected
    header, so it never reaches the signed storage URL the API redirects to.
    """
    headers = {"User-Agent": USER_AGENT}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(asset.url, headers=headers)
    if token := os.environ.get(TOKEN_ENV, "").strip():
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        return urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        error.close()
        hint = f"; {UNAUTHORIZED_HINT}" if error.code in (401, 403) else ""
        raise DownloadError(f"GET {asset.url} failed: HTTP {error.code}{hint}") from error
    except urllib.error.URLError as error:
        raise DownloadError(f"GET {asset.url} failed: {error.reason}") from error


def download(
    asset: Asset,
    directory: Path,
    opener: Opener = dryad_open,
    *,
    log: Callable[[str], None] = print,
) -> Path:
    """Download ``asset`` into ``directory`` and return the verified archive path."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / asset.name
    if final.exists():
        if final.stat().st_size == asset.size and sha256_file(final) == asset.sha256:
            log(f"{final}: already present and verified")
            return final
        log(f"{final}: size/SHA-256 mismatch, downloading again")
        final.unlink()
    part = directory / f"{asset.name}.part"
    offset = part.stat().st_size if part.exists() else 0
    if offset >= asset.size:
        part.unlink()
        offset = 0
    free = shutil.disk_usage(directory).free
    if free < asset.size - offset:
        raise DownloadError(
            f"need {asset.size - offset:,} free bytes in {directory}, only {free:,} available"
        )

    digest = hashlib.sha256()
    response = opener(asset, offset)
    try:
        if offset and response.status != 206:  # range ignored: restart from scratch
            log(f"{asset.name}: server ignored the range request, restarting")
            offset = 0
        elif response.status not in (200, 206):
            raise DownloadError(f"{asset.name}: unexpected HTTP status {response.status}")
        if offset:
            log(f"{asset.name}: resuming at byte {offset:,}")
            with part.open("rb") as existing:
                while chunk := existing.read(CHUNK_SIZE):
                    digest.update(chunk)
        written = offset
        with part.open("ab" if offset else "wb") as file:
            while chunk := response.read(CHUNK_SIZE):
                written += len(chunk)
                if written > asset.size:
                    file.close()
                    part.unlink()
                    raise DownloadError(f"{asset.name}: server sent more than {asset.size} bytes")
                digest.update(chunk)
                file.write(chunk)
    finally:
        response.close()
    if written != asset.size:
        raise DownloadError(
            f"{asset.name}: incomplete download ({written:,} of {asset.size:,} bytes); "
            "rerun to resume"
        )
    if digest.hexdigest() != asset.sha256:
        part.unlink()
        raise DownloadError(f"{asset.name}: SHA-256 mismatch; deleted the download")
    part.replace(final)
    log(f"{final}: downloaded and verified")
    return final


def verify_preparation(prepared: dict, frozen: dict) -> None:
    """Require the fresh preparation to reproduce the frozen, version-controlled tables."""
    differences = [
        key
        for key in ("files", "metadata_sha256", "splits_sha256", "n_trials", "split_counts")
        if prepared.get(key) != frozen.get(key)
    ]
    if differences:
        raise DownloadError(
            "prepared dataset differs from the frozen source.json: " + ", ".join(differences)
        )


def main(argv: Sequence[str] | None = None, opener: Opener = dryad_open) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--dir", type=Path, default=Path("artifacts"), help="archive directory")
    parser.add_argument("--prepare", type=Path, metavar="OUT", help="fresh preparation directory")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--overrides", type=Path, default=DEFAULT_OVERRIDES)
    args = parser.parse_args(argv)
    try:
        archive = download(load_asset(args.source), args.dir, opener)
        if args.prepare:
            from paralysis_pipeline import voice

            prepared = voice.prepare(archive, args.prepare, args.manifest, overrides=args.overrides)
            verify_preparation(prepared, json.loads(args.source.read_text(encoding="utf-8")))
            print(f"{args.prepare}: prepared and matches {args.source}")
    except (DownloadError, FileExistsError, ValueError) as error:
        print(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
