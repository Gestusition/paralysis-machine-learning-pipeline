"""Live check of the pinned manifest against the real ``data-v1`` release.

Skipped by default (no network or credentials in the default suite and CI). Run with::

    B2T25_LIVE=1 uv run pytest -m network tests/test_download_live.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from paralysis_pipeline import download

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("B2T25_LIVE") != "1", reason="set B2T25_LIVE=1"),
]

MANIFEST = Path(__file__).resolve().parents[1] / "datasets" / "b2t25" / "manifest.json"


def test_release_serves_exactly_the_pinned_assets() -> None:  # pragma: no cover - live
    manifest = download.load_manifest(MANIFEST)
    source = download.GitHubReleaseSource(
        manifest.repository, manifest.tag, download.github_token()
    )
    live = source.release_assets()
    for asset in manifest.assets:
        assert asset.name in live, asset.name
        assert live[asset.name]["size"] == asset.size
        assert live[asset.name]["digest"] == f"sha256:{asset.sha256}"


def test_release_stream_starts_with_a_zip_header() -> None:  # pragma: no cover - live
    manifest = download.load_manifest(MANIFEST)
    source = download.GitHubReleaseSource(
        manifest.repository, manifest.tag, download.github_token()
    )
    response = source.open(manifest.assets[0], manifest.assets[0].size - 22)  # ranged tail
    try:
        assert response.status == 206
        assert response.read(4) == b"PK\x05\x06"  # end-of-central-directory record
    finally:
        response.close()
