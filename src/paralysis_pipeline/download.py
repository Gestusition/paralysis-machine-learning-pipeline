"""Download, verify and unpack the pinned ``data-v1`` release assets.

Usage (from the repository root)::

    python -m paralysis_pipeline.download                      # full/ only
    python -m paralysis_pipeline.download --include native20ms baseline

The asset names, sizes and SHA-256 digests come from the version-controlled
``datasets/b2t25/manifest.json``, not from whatever the release currently serves.

How it behaves:

* Downloads stream to ``<name>.part``. Each file is accepted only after its size and
  digest match the manifest; then it is renamed into place.
* An interrupted download keeps its ``.part`` file. A rerun resumes from it when the
  server honours HTTP range requests, and otherwise restarts. A file with the wrong
  digest or an excess size is deleted and never used.
* Archives are verified again before extraction. They are unpacked into a temporary
  directory, checked for path traversal and the expected file count, then moved into
  place. A ``.complete`` marker records every extracted file's path, size and SHA-256.
* Every run re-verifies installed files against that record. Missing or modified files
  are repaired from the verified archive, which is downloaded again if needed. A broken
  installation is never reported as ready.

The repository is private, so a GitHub token is needed. It is read from ``GH_TOKEN`` or
``GITHUB_TOKEN``, or from ``gh auth token``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Protocol

DEFAULT_ROOT = Path("datasets/b2t25")
DEFAULT_MANIFEST = DEFAULT_ROOT / "manifest.json"
DEFAULT_GROUPS = ("full",)
CHUNK_SIZE = 1 << 20
MARKER = ".complete"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class DownloadError(RuntimeError):
    """Raised when an asset cannot be downloaded, verified or unpacked."""


@dataclass(frozen=True)
class Asset:
    name: str
    group: str
    size: int
    sha256: str
    extracts_to: str
    n_files: int
    url: str
    """Release download URL (private repository: fetched through the authenticated API)."""


@dataclass(frozen=True)
class Manifest:
    version: str
    repository: str
    tag: str
    assets: tuple[Asset, ...]

    @property
    def groups(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(a.group for a in self.assets))

    def select(self, groups: Iterable[str]) -> list[Asset]:
        wanted = set(groups)
        unknown = wanted - set(self.groups)
        if unknown:
            raise DownloadError(f"unknown asset groups {sorted(unknown)}; known: {self.groups}")
        return [a for a in self.assets if a.group in wanted]


def load_manifest(path: Path | str) -> Manifest:
    """Read and validate the pinned asset manifest."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        assets = tuple(
            Asset(
                name=str(item["name"]),
                group=str(item["group"]),
                size=int(item["size"]),
                sha256=str(item["sha256"]).lower(),
                extracts_to=str(item["extracts_to"]),
                n_files=int(item["n_files"]),
                url=str(item["url"]),
            )
            for item in payload["assets"]
        )
        manifest = Manifest(
            str(payload["version"]),
            str(payload["release"]["repository"]),
            str(payload["release"]["tag"]),
            assets,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise DownloadError(f"invalid manifest {path}: {error}") from error
    names = [a.name for a in assets]
    if not assets or len(set(names)) != len(names):
        raise DownloadError(f"invalid manifest {path}: assets missing or duplicated")
    for asset in assets:
        expected_url = f"https://github.com/{manifest.repository}/releases/download/{manifest.tag}/{asset.name}"
        if asset.url != expected_url:
            raise DownloadError(f"{asset.name}: url must be {expected_url}")
        if not _SHA256.match(asset.sha256) or asset.size <= 0 or asset.n_files <= 0:
            raise DownloadError(f"invalid manifest entry for {asset.name}")
        if PurePosixPath(asset.extracts_to).name != asset.extracts_to or asset.extracts_to in {
            "",
            ".",
            "..",
        }:
            raise DownloadError(f"invalid extraction directory for {asset.name}")
    return manifest


def sha256_file(path: Path, chunk_size: int = CHUNK_SIZE) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


class Response(Protocol):
    status: int

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...


class AssetSource(Protocol):
    def open(self, asset: Asset, offset: int) -> Response:
        """Open a byte stream for ``asset`` starting at ``offset`` (206 if honoured)."""
        ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def github_token(run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run) -> str:
    for name in ("GH_TOKEN", "GITHUB_TOKEN"):
        if token := os.environ.get(name, "").strip():
            return token
    try:
        result = run(["gh", "auth", "token"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise DownloadError(
            "no GitHub token: set GH_TOKEN, or install the GitHub CLI and run `gh auth login`"
        ) from error
    token = result.stdout.strip()
    if not token:
        raise DownloadError("`gh auth token` returned an empty token; run `gh auth login`")
    return token


class GitHubReleaseSource:
    """Stream release assets of a (private) repository through the GitHub API.

    The API answers an asset request with a redirect to a signed storage URL. That URL
    is fetched without the Authorization header, which storage would reject.
    """

    def __init__(
        self,
        repository: str,
        tag: str,
        token: str,
        opener: urllib.request.OpenerDirector | None = None,
        api: str = "https://api.github.com",
    ) -> None:
        self.repository = repository
        self.tag = tag
        self._token = token
        self._opener = opener or urllib.request.build_opener(_NoRedirect)
        self._api = api
        self._assets: dict[str, dict[str, object]] | None = None

    def _request(self, url: str, headers: dict[str, str]) -> BinaryIO:
        try:
            return self._opener.open(urllib.request.Request(url, headers=headers), timeout=60)
        except urllib.error.HTTPError as error:
            if error.code in (301, 302, 303, 307, 308):
                return error  # redirect captured by _NoRedirect
            error.close()
            raise DownloadError(f"GET {url} failed: HTTP {error.code}") from error
        except urllib.error.URLError as error:
            raise DownloadError(f"GET {url} failed: {error.reason}") from error

    def _auth(self, accept: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}", "Accept": accept}

    def release_assets(self) -> dict[str, dict[str, object]]:
        """Live listing of the release: name -> id, size and GitHub's digest."""
        if self._assets is None:
            url = f"{self._api}/repos/{self.repository}/releases/tags/{self.tag}"
            with self._request(url, self._auth("application/vnd.github+json")) as response:
                release = json.load(response)
            self._assets = {
                a["name"]: {"id": int(a["id"]), "size": a.get("size"), "digest": a.get("digest")}
                for a in release.get("assets", [])
            }
        return self._assets

    def asset_ids(self) -> dict[str, int]:
        return {name: int(info["id"]) for name, info in self.release_assets().items()}  # type: ignore[call-overload]

    def open(self, asset: Asset, offset: int) -> Response:
        ids = self.asset_ids()
        if asset.name not in ids:
            raise DownloadError(f"release {self.tag} has no asset {asset.name}")
        url = f"{self._api}/repos/{self.repository}/releases/assets/{ids[asset.name]}"
        response = self._request(url, self._auth("application/octet-stream"))
        location = response.headers.get("Location")
        response.close()
        if location is None:
            raise DownloadError(f"no download redirect for {asset.name}")
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        return self._request(location, headers)  # type: ignore[return-value]


def download_asset(asset: Asset, directory: Path, source: AssetSource) -> Path:
    """Download ``asset`` into ``directory`` and return the verified archive path."""
    directory.mkdir(parents=True, exist_ok=True)
    final = directory / asset.name
    if final.exists():
        if final.stat().st_size == asset.size and sha256_file(final) == asset.sha256:
            return final
        final.unlink()  # corrupt or stale: never trust it
    part = directory / f"{asset.name}.part"
    offset = part.stat().st_size if part.exists() else 0
    if offset >= asset.size:
        part.unlink()
        offset = 0

    digest = hashlib.sha256()
    if offset:
        with part.open("rb") as existing:
            while chunk := existing.read(CHUNK_SIZE):
                digest.update(chunk)
    response = source.open(asset, offset)
    try:
        if offset and response.status != 206:  # range ignored: restart from scratch
            offset, digest = 0, hashlib.sha256()
        with part.open("ab" if offset else "wb") as out:
            while chunk := response.read(CHUNK_SIZE):
                out.write(chunk)
                digest.update(chunk)
    finally:
        response.close()

    size = part.stat().st_size
    if size < asset.size:  # connection ended early: keep the part file for resuming
        raise DownloadError(
            f"{asset.name}: incomplete download ({size}/{asset.size} bytes); rerun to resume"
        )
    if size != asset.size or digest.hexdigest() != asset.sha256:
        part.unlink()
        raise DownloadError(f"{asset.name}: checksum or size mismatch; download removed")
    os.replace(part, final)
    return final


def _hash_tree(directory: Path) -> dict[str, dict[str, object]]:
    """Size and SHA-256 of every file below ``directory`` (streamed, bounded memory)."""
    return {
        path.relative_to(directory).as_posix(): {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != MARKER and not path.name.startswith("._")
    }


def verify_installation(target: Path, asset: Asset) -> str | None:
    """Return ``None`` if ``target`` holds exactly the verified files, else the problem.

    The ``.complete`` marker records every extracted file's path, size and SHA-256 at
    verified-extraction time. Every installed file is re-hashed against it, so missing,
    truncated or modified files are detected. macOS ``._*`` sidecar files are ignored.
    """
    marker = target / MARKER
    if not marker.is_file():
        return "not installed" if not target.exists() else "no completion marker"
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        files = dict(record["files"])
        archive_sha = record["archive_sha256"]
    except ValueError, KeyError, TypeError:
        return "unreadable completion marker"
    if archive_sha != asset.sha256:
        return "installed from a different archive version"
    if len(files) != asset.n_files:
        return f"marker lists {len(files)} files, expected {asset.n_files}"
    for relative, expected in sorted(files.items()):
        parts = PurePosixPath(relative).parts
        if PurePosixPath(relative).is_absolute() or ".." in parts:
            return f"unsafe path in completion marker: {relative!r}"
        path = target / relative
        if not path.is_file():
            return f"missing file {relative}"
        if path.stat().st_size != expected.get("size"):
            return f"size changed: {relative}"
        if sha256_file(path) != expected.get("sha256"):
            return f"content changed: {relative}"
    installed = {
        path.relative_to(target).as_posix()
        for path in target.rglob("*")
        if path.is_file() and path.name != MARKER and not path.name.startswith("._")
    }
    extra = installed - set(files)
    if extra:
        return f"unexpected file: {sorted(extra)[0]}"
    return None


def extract_asset(archive: Path, asset: Asset, root: Path) -> Path:
    """Verify ``archive`` and unpack it to ``root / asset.extracts_to``.

    An installation that passes :func:`verify_installation` is left untouched. Otherwise
    the target is rebuilt from the verified archive, and the marker records every
    extracted file's path, size and SHA-256.
    """
    target = root / asset.extracts_to
    if verify_installation(target, asset) is None:
        return target
    if archive.stat().st_size != asset.size or sha256_file(archive) != asset.sha256:
        raise DownloadError(f"{archive.name}: checksum mismatch, refusing to extract")
    staging = root / f".extract-{asset.extracts_to}"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                parts = PurePosixPath(member.filename).parts
                if (
                    PurePosixPath(member.filename).is_absolute()
                    or ".." in parts
                    or not parts
                    or parts[0] != asset.extracts_to
                ):
                    raise DownloadError(f"{archive.name}: unsafe member {member.filename!r}")
            bundle.extractall(staging)
        files = _hash_tree(staging / asset.extracts_to)
        if len(files) != asset.n_files:
            raise DownloadError(
                f"{archive.name}: expected {asset.n_files} files, found {len(files)}"
            )
        if target.exists():
            shutil.rmtree(target)
        os.replace(staging / asset.extracts_to, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    record = {"archive": asset.name, "archive_sha256": asset.sha256, "files": files}
    (target / MARKER).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    return target


def setup(
    root: Path,
    manifest: Manifest,
    source: AssetSource,
    groups: Sequence[str] = DEFAULT_GROUPS,
    keep_archives: bool = True,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Download, verify and unpack the selected asset groups below ``root``.

    Existing installations are re-verified file by file. A damaged one is rebuilt from
    the verified archive (downloaded again if needed). If the result still fails
    verification, :class:`DownloadError` is raised; a broken install is never reported
    as ready.
    """
    targets = []
    for asset in manifest.select(groups):
        target = root / asset.extracts_to
        problem = verify_installation(target, asset)
        if problem is None:
            log(f"{asset.name}: already set up in {target} ({asset.n_files} files verified)")
            targets.append(target)
            continue
        if problem == "not installed":
            log(f"{asset.name}: downloading {asset.size / 2**20:.0f} MiB")
        else:
            log(f"{asset.name}: installation damaged ({problem}); repairing")
        archive = download_asset(asset, root, source)
        extract_asset(archive, asset, root)
        remaining = verify_installation(target, asset)
        if remaining is not None:
            raise DownloadError(f"{asset.name}: setup failed verification ({remaining})")
        log(f"{asset.name}: verified and extracted to {target}")
        if not keep_archives:
            archive.unlink()
        targets.append(target)
    return targets


def main(argv: Sequence[str] | None = None, source: AssetSource | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify the team dataset")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--include", nargs="*", default=[], help="optional groups: native20ms baseline"
    )
    parser.add_argument("--remove-archives", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        if source is None:  # pragma: no cover - needs network and a token
            source = GitHubReleaseSource(manifest.repository, manifest.tag, github_token())
        setup(
            args.root,
            manifest,
            source,
            groups=[*DEFAULT_GROUPS, *args.include],
            keep_archives=not args.remove_archives,
        )
    except DownloadError as error:
        print(f"error: {error}")
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
