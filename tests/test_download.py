from __future__ import annotations

import email.message
import hashlib
import io
import json
import subprocess
import urllib.error
import zipfile
from pathlib import Path

import pytest

from paralysis_pipeline import download

REPO_MANIFEST = Path(__file__).resolve().parents[1] / "datasets" / "b2t25" / "manifest.json"


def _zip(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for name, content in members.items():
            bundle.writestr(name, content)
    return buffer.getvalue()


FULL = _zip({"full/t15.2023.08.13.h5": b"a" * 3000, "full/t15.2024.03.08.h5": b"b" * 2000})
EXTRA = _zip({"native_20ms/t15.2023.08.13.h5": b"c" * 500})


def _entry(name: str, payload: bytes, group: str, target: str, n_files: int) -> dict:
    return {
        "url": f"https://github.com/owner/repo/releases/download/data-test/{name}",
        "name": name,
        "group": group,
        "size": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
        "extracts_to": target,
        "n_files": n_files,
    }


def _write_manifest(path: Path, assets: list[dict]) -> Path:
    path.write_text(
        json.dumps(
            {
                "version": "data-test",
                "release": {"repository": "owner/repo", "tag": "data-test"},
                "assets": assets,
            }
        )
    )
    return path


@pytest.fixture
def manifest(tmp_path: Path) -> download.Manifest:
    path = _write_manifest(
        tmp_path / "manifest.json",
        [
            _entry("full.zip", FULL, "full", "full", 2),
            _entry("extra.zip", EXTRA, "native20ms", "native_20ms", 1),
        ],
    )
    return download.load_manifest(path)


class FakeResponse:
    def __init__(self, payload: bytes, status: int = 200) -> None:
        self._stream = io.BytesIO(payload)
        self.status = status

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def close(self) -> None:
        self._stream.close()


class FakeSource:
    def __init__(self, payloads: dict[str, bytes], ranges: bool = True, cut: int | None = None):
        self.payloads = payloads
        self.ranges = ranges
        self.cut = cut
        self.calls: list[tuple[str, int]] = []

    def open(self, asset: download.Asset, offset: int) -> FakeResponse:
        self.calls.append((asset.name, offset))
        payload = self.payloads[asset.name]
        if offset and self.ranges:
            payload, status = payload[offset:], 206
        else:
            status = 200
        if self.cut is not None:
            payload = payload[: self.cut]
        return FakeResponse(payload, status)


def test_repository_manifest_pins_all_release_assets() -> None:
    manifest = download.load_manifest(REPO_MANIFEST)
    assert manifest.tag == "data-v1"
    assert manifest.groups == ("full", "native20ms", "baseline")
    assert {a.extracts_to for a in manifest.assets} == {
        "full",
        "native_20ms",
        "t15_pretrained_rnn_baseline",
    }


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda e: e.update(sha256="abc"), "invalid manifest entry"),
        (lambda e: e.update(size=0), "invalid manifest entry"),
        (lambda e: e.update(extracts_to="../escape"), "invalid extraction"),
        (lambda e: e.update(extracts_to=".."), "invalid extraction"),
        (lambda e: e.pop("sha256"), "invalid manifest"),
        (lambda e: e.update(url="https://example.com/full.zip"), "url must be"),
    ],
)
def test_load_manifest_rejects_invalid_entries(tmp_path: Path, change, message) -> None:
    entry = _entry("full.zip", FULL, "full", "full", 2)
    change(entry)
    with pytest.raises(download.DownloadError, match=message):
        download.load_manifest(_write_manifest(tmp_path / "m.json", [entry]))


def test_load_manifest_rejects_duplicates_and_missing_files(tmp_path: Path) -> None:
    entry = _entry("full.zip", FULL, "full", "full", 2)
    with pytest.raises(download.DownloadError, match="missing or duplicated"):
        download.load_manifest(_write_manifest(tmp_path / "m.json", [entry, entry]))
    with pytest.raises(download.DownloadError, match="invalid manifest"):
        download.load_manifest(tmp_path / "absent.json")


def test_setup_downloads_verifies_extracts_and_skips_on_rerun(manifest, tmp_path: Path) -> None:
    root = tmp_path / "b2t25"
    source = FakeSource({"full.zip": FULL, "extra.zip": EXTRA})
    logs: list[str] = []
    targets = download.setup(root, manifest, source, log=logs.append)
    assert targets == [root / "full"]
    assert sorted(p.name for p in (root / "full").iterdir()) == [
        ".complete",
        "t15.2023.08.13.h5",
        "t15.2024.03.08.h5",
    ]
    assert source.calls == [("full.zip", 0)]  # optional groups are not downloaded
    assert not list(root.glob("*.part")) and not list(root.glob(".extract-*"))

    download.setup(root, manifest, source, log=logs.append)
    assert source.calls == [("full.zip", 0)]
    assert "already set up" in logs[-1]

    with pytest.raises(download.DownloadError, match="unknown asset groups"):
        manifest.select(["everything"])


def test_setup_optional_group_and_archive_removal(manifest, tmp_path: Path) -> None:
    root = tmp_path / "b2t25"
    source = FakeSource({"full.zip": FULL, "extra.zip": EXTRA})
    download.setup(root, manifest, source, ["full", "native20ms"], keep_archives=False, log=print)
    assert (root / "native_20ms" / "t15.2023.08.13.h5").read_bytes() == b"c" * 500
    assert not (root / "full.zip").exists() and not (root / "extra.zip").exists()


def test_interrupted_download_keeps_part_and_resumes_with_range(manifest, tmp_path) -> None:
    asset = manifest.assets[0]
    cut = FakeSource({"full.zip": FULL}, cut=1000)
    with pytest.raises(download.DownloadError, match="rerun to resume"):
        download.download_asset(asset, tmp_path, cut)
    assert (tmp_path / "full.zip.part").stat().st_size == 1000
    assert not (tmp_path / "full.zip").exists()

    resume = FakeSource({"full.zip": FULL})
    path = download.download_asset(asset, tmp_path, resume)
    assert resume.calls == [("full.zip", 1000)]
    assert path.read_bytes() == FULL
    assert download.download_asset(asset, tmp_path, resume) == path  # verified file reused
    assert len(resume.calls) == 1


def test_resume_restarts_when_range_is_ignored(manifest, tmp_path: Path) -> None:
    asset = manifest.assets[0]
    (tmp_path / "full.zip.part").write_bytes(FULL[:500])
    path = download.download_asset(asset, tmp_path, FakeSource({"full.zip": FULL}, ranges=False))
    assert path.read_bytes() == FULL


def test_oversized_part_and_corrupt_downloads_are_never_accepted(manifest, tmp_path) -> None:
    asset = manifest.assets[0]
    (tmp_path / "full.zip.part").write_bytes(b"x" * (asset.size + 5))
    source = FakeSource({"full.zip": FULL})
    download.download_asset(asset, tmp_path, source)
    assert source.calls == [("full.zip", 0)]

    (tmp_path / "full.zip").write_bytes(b"corrupt")  # stale archive is replaced
    assert download.download_asset(asset, tmp_path, source).read_bytes() == FULL

    (tmp_path / "full.zip").unlink()
    bad = FakeSource({"full.zip": FULL[:-1] + b"!"})
    with pytest.raises(download.DownloadError, match="checksum or size mismatch"):
        download.download_asset(asset, tmp_path, bad)
    assert not (tmp_path / "full.zip.part").exists() and not (tmp_path / "full.zip").exists()


def test_extract_refuses_corrupt_or_unsafe_archives(tmp_path: Path) -> None:
    def check(payload: bytes, n_files: int, message: str, archive_bytes: bytes | None = None):
        entry = _entry("a.zip", payload, "full", "full", n_files)
        asset = download.load_manifest(_write_manifest(tmp_path / "m.json", [entry])).assets[0]
        archive = tmp_path / "a.zip"
        archive.write_bytes(archive_bytes if archive_bytes is not None else payload)
        with pytest.raises(download.DownloadError, match=message):
            download.extract_asset(archive, asset, tmp_path / "root")
        assert not (tmp_path / "root" / "full").exists()

    check(FULL, 2, "checksum mismatch", archive_bytes=FULL[:-1] + b"?")
    check(_zip({"../evil.h5": b"x"}), 1, "unsafe member")
    check(_zip({"other/x.h5": b"x"}), 1, "unsafe member")
    check(FULL, 3, "expected 3 files, found 2")


def test_extract_replaces_unmarked_target(manifest, tmp_path: Path) -> None:
    asset = manifest.assets[0]
    root = tmp_path / "root"
    (root / "full").mkdir(parents=True)
    (root / "full" / "leftover.h5").write_bytes(b"old")
    archive = tmp_path / "full.zip"
    archive.write_bytes(FULL)
    download.extract_asset(archive, asset, root)
    assert not (root / "full" / "leftover.h5").exists()
    record = json.loads((root / "full" / ".complete").read_text())
    assert record["archive_sha256"] == asset.sha256
    assert sorted(record["files"]) == ["t15.2023.08.13.h5", "t15.2024.03.08.h5"]
    assert record["files"]["t15.2024.03.08.h5"] == {
        "size": 2000,
        "sha256": hashlib.sha256(b"b" * 2000).hexdigest(),
    }
    archive.unlink()  # an intact, verified installation needs no archive
    assert download.extract_asset(archive, asset, root) == root / "full"


def test_main_reports_success_and_errors(manifest, tmp_path: Path, capsys) -> None:
    manifest_path = _write_manifest(
        tmp_path / "cli.json", [_entry("full.zip", FULL, "full", "full", 2)]
    )
    args = ["--root", str(tmp_path / "out"), "--manifest", str(manifest_path)]
    assert download.main(args, source=FakeSource({"full.zip": FULL})) == 0
    assert download.main([*args, "--include", "baseline"], source=FakeSource({})) == 1
    assert "unknown asset groups" in capsys.readouterr().out


def test_github_token_sources(monkeypatch) -> None:
    monkeypatch.setenv("GH_TOKEN", " from-env ")
    assert download.github_token() == "from-env"
    monkeypatch.delenv("GH_TOKEN")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)

    def ok(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="from-gh\n")

    def empty(*args, **kwargs):
        return subprocess.CompletedProcess(args, 0, stdout="\n")

    def missing(*args, **kwargs):
        raise FileNotFoundError("gh")

    assert download.github_token(run=ok) == "from-gh"
    with pytest.raises(download.DownloadError, match="empty token"):
        download.github_token(run=empty)
    with pytest.raises(download.DownloadError, match="no GitHub token"):
        download.github_token(run=missing)


class FakeOpener:
    """Imitates the GitHub API, its storage redirect and the storage server."""

    def __init__(self, release: dict, location: str | None = "https://storage/x") -> None:
        self.release = release
        self.location = location
        self.requests: list[tuple[str, dict[str, str]]] = []

    def open(self, request, timeout):
        headers = {k.lower(): v for k, v in request.header_items()}
        self.requests.append((request.full_url, headers))
        url = request.full_url
        if url.endswith("/releases/tags/data-v1"):
            return io.BytesIO(json.dumps(self.release).encode())
        if "/releases/assets/" in url:
            message = email.message.Message()
            if self.location:
                message["Location"] = self.location
            raise urllib.error.HTTPError(url, 302, "Found", message, None)
        if url.startswith("https://storage/"):
            return FakeResponse(b"payload", 206 if "range" in headers else 200)
        raise urllib.error.HTTPError(url, 404, "Not Found", email.message.Message(), None)


def test_github_release_source_follows_redirect_without_credentials() -> None:
    asset = download.Asset("full.zip", "full", 7, "0" * 64, "full", 1, "https://x/full.zip")
    opener = FakeOpener({"assets": [{"name": "full.zip", "id": 42}]})
    source = download.GitHubReleaseSource("owner/repo", "data-v1", "secret", opener=opener)
    response = source.open(asset, 3)
    assert response.status == 206 and response.read() == b"payload"
    api, asset_call, storage = opener.requests
    assert api[1]["authorization"] == "Bearer secret"
    assert asset_call[0].endswith("/releases/assets/42")
    assert asset_call[1]["accept"] == "application/octet-stream"
    assert "authorization" not in storage[1]
    assert storage[1]["range"] == "bytes=3-"
    source.open(asset, 0)
    assert len(opener.requests) == 5  # release listing is cached


def test_github_release_source_errors() -> None:
    asset = download.Asset("full.zip", "full", 7, "0" * 64, "full", 1, "https://x/full.zip")
    missing = download.GitHubReleaseSource("o/r", "data-v1", "t", opener=FakeOpener({"assets": []}))
    with pytest.raises(download.DownloadError, match="has no asset"):
        missing.open(asset, 0)
    no_redirect = download.GitHubReleaseSource(
        "o/r", "data-v1", "t", opener=FakeOpener({"assets": [{"name": "full.zip", "id": 1}]}, None)
    )
    with pytest.raises(download.DownloadError, match="no download redirect"):
        no_redirect.open(asset, 0)
    wrong_tag = download.GitHubReleaseSource("o/r", "data-v0", "t", opener=FakeOpener({}))
    with pytest.raises(download.DownloadError, match="HTTP 404"):
        wrong_tag.asset_ids()

    class Offline:
        def open(self, request, timeout):
            raise urllib.error.URLError("offline")

    with pytest.raises(download.DownloadError, match="offline"):
        download.GitHubReleaseSource("o/r", "data-v1", "t", opener=Offline()).asset_ids()


def test_default_opener_does_not_follow_redirects() -> None:
    source = download.GitHubReleaseSource("o/r", "data-v1", "t")
    handlers = [type(h).__name__ for h in source._opener.handlers]
    assert "_NoRedirect" in handlers
    assert download._NoRedirect().redirect_request() is None


def _installed(manifest, tmp_path: Path) -> tuple[Path, FakeSource, list[str]]:
    root = tmp_path / "b2t25"
    source = FakeSource({"full.zip": FULL, "extra.zip": EXTRA})
    logs: list[str] = []
    download.setup(root, manifest, source, log=logs.append)
    return root, source, logs


def test_intact_installation_rerun_is_verified_and_untouched(manifest, tmp_path) -> None:
    root, source, logs = _installed(manifest, tmp_path)
    before = (root / "full" / "t15.2023.08.13.h5").stat().st_mtime_ns
    (root / "full" / "._t15.2023.08.13.h5").write_bytes(b"macos sidecar")  # ignored
    download.setup(root, manifest, source, log=logs.append)
    assert logs[-1].endswith("(2 files verified)")
    assert source.calls == [("full.zip", 0)]
    assert (root / "full" / "t15.2023.08.13.h5").stat().st_mtime_ns == before


@pytest.mark.parametrize(
    ("damage", "problem"),
    [
        (lambda full: (full / "t15.2024.03.08.h5").unlink(), "missing file t15.2024.03.08.h5"),
        (
            lambda full: (full / "t15.2023.08.13.h5").write_bytes(b"z" * 3000),
            "content changed: t15.2023.08.13.h5",
        ),
        (
            lambda full: (full / "t15.2023.08.13.h5").write_bytes(b"short"),
            "size changed: t15.2023.08.13.h5",
        ),
        (lambda full: (full / ".complete").write_text("70d90c\n"), "unreadable completion marker"),
        (lambda full: (full / ".complete").unlink(), "no completion marker"),
    ],
)
def test_damaged_installation_with_marker_is_repaired(manifest, tmp_path, damage, problem):
    root, source, logs = _installed(manifest, tmp_path)
    damage(root / "full")
    assert download.verify_installation(root / "full", manifest.assets[0]) == problem
    download.setup(root, manifest, source, log=logs.append)
    assert f"installation damaged ({problem}); repairing" in logs[-2]
    assert download.verify_installation(root / "full", manifest.assets[0]) is None
    assert (root / "full" / "t15.2023.08.13.h5").read_bytes() == b"a" * 3000
    assert (root / "full" / "t15.2024.03.08.h5").read_bytes() == b"b" * 2000
    assert source.calls == [("full.zip", 0)]  # repaired from the verified local archive


def test_repair_downloads_again_when_archive_is_gone(manifest, tmp_path) -> None:
    root, source, logs = _installed(manifest, tmp_path)
    (root / "full.zip").unlink()
    (root / "full" / "t15.2024.03.08.h5").unlink()
    download.setup(root, manifest, source, log=logs.append)
    assert source.calls == [("full.zip", 0), ("full.zip", 0)]
    assert download.verify_installation(root / "full", manifest.assets[0]) is None


def test_installation_rejects_unrecorded_input_files(manifest, tmp_path):
    root, source, _ = _installed(manifest, tmp_path)
    extra = root / "full/t15.2025.01.01.h5"
    extra.write_bytes(b"unverified neural input")
    assert "unexpected file" in download.verify_installation(root / "full", manifest.assets[0])
    download.setup(root, manifest, source, log=[].append)
    assert not extra.exists()
    assert download.verify_installation(root / "full", manifest.assets[0]) is None


def test_failed_repair_never_reports_success(manifest, tmp_path, monkeypatch, capsys) -> None:
    root, source, logs = _installed(manifest, tmp_path)
    (root / "full" / "t15.2024.03.08.h5").unlink()
    monkeypatch.setattr(download, "extract_asset", lambda *args: None)  # repair does nothing
    repair_logs: list[str] = []
    with pytest.raises(download.DownloadError, match="failed verification"):
        download.setup(root, manifest, source, log=repair_logs.append)
    assert repair_logs == [
        "full.zip: installation damaged (missing file t15.2024.03.08.h5); repairing"
    ]

    manifest_path = tmp_path / "cli.json"
    manifest_path.write_text(
        json.dumps(
            {
                "version": "data-test",
                "release": {"repository": "owner/repo", "tag": "data-test"},
                "assets": [_entry("full.zip", FULL, "full", "full", 2)],
            }
        )
    )
    code = download.main(["--root", str(root), "--manifest", str(manifest_path)], source=source)
    assert code == 1
    assert "failed verification (missing file t15.2024.03.08.h5)" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("record", "problem"),
    [
        ({"archive_sha256": "0" * 64, "files": {}}, "different archive version"),
        ({"files": {}}, "unreadable completion"),
        (None, "marker lists 1 files"),
        ("unsafe", "unsafe path"),
    ],
)
def test_verify_installation_rejects_untrustworthy_markers(manifest, tmp_path, record, problem):
    root, _, _ = _installed(manifest, tmp_path)
    marker = root / "full" / ".complete"
    current = json.loads(marker.read_text())
    if record is None:
        current["files"].pop("t15.2023.08.13.h5")
    elif record == "unsafe":
        meta = current["files"].pop("t15.2023.08.13.h5")
        current["files"]["../t15.2023.08.13.h5"] = meta
    else:
        current = record
    marker.write_text(json.dumps(current))
    assert problem in download.verify_installation(root / "full", manifest.assets[0])
    assert download.verify_installation(tmp_path / "nowhere", manifest.assets[0]) == (
        "not installed"
    )
