from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from paralysis_pipeline import download
from paralysis_pipeline.download import Asset, DownloadError

PAYLOAD = bytes(range(256)) * 40


class FakeResponse:
    def __init__(self, body: bytes, status: int) -> None:
        self.body, self.status, self.closed = body, status, False

    def read(self, size: int = -1) -> bytes:
        chunk, self.body = (self.body, b"") if size < 0 else (self.body[:size], self.body[size:])
        return chunk

    def close(self) -> None:
        self.closed = True


class FakeDryad:
    """Serve ``body``; honour ranges unless told not to, and record each request offset."""

    def __init__(self, body: bytes = PAYLOAD, *, ranges: bool = True, status: int = 200):
        self.body, self.ranges, self.status = body, ranges, status
        self.offsets: list[int] = []
        self.responses: list[FakeResponse] = []

    def __call__(self, asset: Asset, offset: int) -> FakeResponse:
        self.offsets.append(offset)
        if offset and self.ranges:
            response = FakeResponse(self.body[offset:], 206)
        else:
            response = FakeResponse(self.body, self.status)
        self.responses.append(response)
        return response


def _asset(body: bytes = PAYLOAD) -> Asset:
    return Asset("t15_neural_data.zip", 4750565, len(body), hashlib.sha256(body).hexdigest())


def _source(tmp_path: Path, body: bytes, **extra) -> Path:
    path = tmp_path / "source.json"
    asset = {
        "file": "t15_neural_data.zip",
        "file_id": 4750565,
        "size": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "metadata_url": "https://datadryad.org/api/v2/files/4750565",
    }
    path.write_text(json.dumps({"asset": asset} | extra))
    return path


def test_pinned_repository_record_is_valid() -> None:
    asset = download.load_asset(download.DEFAULT_SOURCE)
    assert asset.name == "t15_neural_data.zip" and asset.size == 26_158_469_306
    assert asset.url == "https://datadryad.org/api/v2/files/4750565/download"


@pytest.mark.parametrize(
    "change",
    [
        {"file": "../escape.zip"},
        {"file": "archive.tar"},
        {"sha256": "abc"},
        {"size": 0},
        {"metadata_url": "https://example.org/api/v2/files/4750565"},
    ],
)
def test_invalid_source_records_are_rejected(tmp_path: Path, change: dict) -> None:
    path = _source(tmp_path, PAYLOAD)
    record = json.loads(path.read_text())
    record["asset"] |= change
    path.write_text(json.dumps(record))
    with pytest.raises(DownloadError, match="unexpected asset fields"):
        download.load_asset(path)
    path.write_text("{}")
    with pytest.raises(DownloadError, match="invalid source record"):
        download.load_asset(path)


def test_download_verifies_and_reuses_the_archive(tmp_path: Path) -> None:
    server, log = FakeDryad(), []
    path = download.download(_asset(), tmp_path, server, log=log.append)
    assert path.read_bytes() == PAYLOAD and not (tmp_path / f"{path.name}.part").exists()
    assert server.offsets == [0] and all(r.closed for r in server.responses)
    assert download.download(_asset(), tmp_path, server, log=log.append) == path
    assert server.offsets == [0] and "already present" in log[-1]


def test_corrupt_archive_in_place_is_downloaded_again(tmp_path: Path) -> None:
    (tmp_path / "t15_neural_data.zip").write_bytes(b"x" * len(PAYLOAD))
    server = FakeDryad()
    path = download.download(_asset(), tmp_path, server, log=lambda _: None)
    assert path.read_bytes() == PAYLOAD and server.offsets == [0]


def test_interrupted_download_resumes_from_the_part_file(tmp_path: Path) -> None:
    (tmp_path / "t15_neural_data.zip.part").write_bytes(PAYLOAD[:1000])
    server = FakeDryad()
    path = download.download(_asset(), tmp_path, server, log=lambda _: None)
    assert server.offsets == [1000] and path.read_bytes() == PAYLOAD


def test_ignored_range_restarts_and_oversized_part_is_discarded(tmp_path: Path) -> None:
    part = tmp_path / "t15_neural_data.zip.part"
    part.write_bytes(PAYLOAD[:500])
    server = FakeDryad(ranges=False)
    assert download.download(_asset(), tmp_path, server, log=lambda _: None).read_bytes() == PAYLOAD
    (tmp_path / "t15_neural_data.zip").unlink()
    part.write_bytes(PAYLOAD + b"extra")
    server = FakeDryad()
    download.download(_asset(), tmp_path, server, log=lambda _: None)
    assert server.offsets == [0]


def test_wrong_digest_excess_bytes_and_short_reads_are_errors(tmp_path: Path) -> None:
    part = tmp_path / "t15_neural_data.zip.part"
    with pytest.raises(DownloadError, match="SHA-256 mismatch"):
        download.download(_asset(), tmp_path, FakeDryad(PAYLOAD[::-1]), log=lambda _: None)
    assert not part.exists()
    with pytest.raises(DownloadError, match="more than"):
        download.download(_asset(), tmp_path, FakeDryad(PAYLOAD + b"!"), log=lambda _: None)
    assert not part.exists()
    with pytest.raises(DownloadError, match="incomplete download"):
        download.download(_asset(), tmp_path, FakeDryad(PAYLOAD[:-7]), log=lambda _: None)
    assert part.stat().st_size == len(PAYLOAD) - 7  # kept for a later resume
    with pytest.raises(DownloadError, match="HTTP status 404"):
        download.download(_asset(), tmp_path / "new", FakeDryad(status=404), log=lambda _: None)


def test_insufficient_disk_space_is_reported_before_downloading(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(download.shutil, "disk_usage", lambda _: type("U", (), {"free": 10})())
    server = FakeDryad()
    with pytest.raises(DownloadError, match="free bytes"):
        download.download(_asset(), tmp_path, server, log=lambda _: None)
    assert server.offsets == []


def test_dryad_open_sends_range_and_wraps_http_errors(monkeypatch) -> None:
    import urllib.error

    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request)
        if request.get_header("Range") == "bytes=5-":
            raise urllib.error.HTTPError(request.full_url, 503, "busy", {}, None)
        if request.get_header("Range"):
            raise urllib.error.URLError("offline")
        return FakeResponse(b"ok", 200)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    assert download.dryad_open(_asset(), 0).read() == b"ok"
    assert seen[0].full_url.endswith("/files/4750565/download")
    assert seen[0].get_header("Range") is None and "User-agent" in seen[0].headers
    with pytest.raises(DownloadError, match="HTTP 503"):
        download.dryad_open(_asset(), 5)
    with pytest.raises(DownloadError, match="offline"):
        download.dryad_open(_asset(), 6)


def test_verify_preparation_names_differing_tables() -> None:
    frozen = {"files": {"a.h5": "1"}, "metadata_sha256": "m", "splits_sha256": "s"}
    download.verify_preparation(dict(frozen), frozen)
    with pytest.raises(DownloadError, match="metadata_sha256, splits_sha256"):
        download.verify_preparation(frozen | {"metadata_sha256": "x", "splits_sha256": "y"}, frozen)


def test_cli_downloads_prepares_and_checks_frozen_tables(tmp_path, voice_source, capsys) -> None:
    archive, manifest = voice_source
    body = archive.read_bytes()
    reference = tmp_path / "reference"
    from paralysis_pipeline import voice

    frozen = voice.prepare(archive, reference, manifest)
    source = _source(
        tmp_path,
        body,
        **{
            k: frozen[k]
            for k in ("files", "metadata_sha256", "splits_sha256", "n_trials", "split_counts")
        },
    )
    common = ["--source", str(source), "--manifest", str(manifest), "--dir", str(tmp_path / "dl")]
    overrides = tmp_path / "none.json"
    overrides.write_text("{}")
    common += ["--overrides", str(overrides)]
    code = download.main([*common, "--prepare", str(tmp_path / "fresh")], FakeDryad(body))
    assert code == 0, capsys.readouterr().out
    assert "prepared and matches" in capsys.readouterr().out

    record = json.loads(source.read_text())
    record["splits_sha256"] = "0" * 64
    source.write_text(json.dumps(record))
    code = download.main([*common, "--prepare", str(tmp_path / "other")], FakeDryad(body))
    assert code == 1 and "splits_sha256" in capsys.readouterr().out
    code = download.main([*common, "--prepare", str(tmp_path / "other")], FakeDryad(body))
    assert code == 1 and "fresh" in capsys.readouterr().out


def test_cli_without_prepare_only_downloads(tmp_path, capsys) -> None:
    source = _source(tmp_path, PAYLOAD)
    assert download.main(["--source", str(source), "--dir", str(tmp_path)], FakeDryad()) == 0
    assert (tmp_path / "t15_neural_data.zip").read_bytes() == PAYLOAD
    assert download.main(["--source", str(tmp_path / "missing.json")], FakeDryad()) == 1
    assert "invalid source record" in capsys.readouterr().out


def test_dryad_open_sends_token_only_to_dryad_and_explains_401(monkeypatch) -> None:
    import urllib.error

    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request)
        if request.get_header("Range"):
            raise urllib.error.HTTPError(request.full_url, 401, "unauthorized", {}, None)
        return FakeResponse(b"ok", 200)

    monkeypatch.setattr(download.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("DRYAD_TOKEN", " secret ")
    download.dryad_open(_asset(), 0)
    assert seen[0].unredirected_hdrs == {"Authorization": "Bearer secret"}
    assert "Authorization" not in seen[0].headers
    with pytest.raises(DownloadError, match="HTTP 401; Dryad API downloads need an API token"):
        download.dryad_open(_asset(), 9)
    monkeypatch.delenv("DRYAD_TOKEN")
    download.dryad_open(_asset(), 0)
    assert seen[-1].unredirected_hdrs == {}
