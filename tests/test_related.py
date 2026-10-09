import hashlib
import json

import pytest

from paralysis_pipeline.related import load_catalog, main, verify_archive


def test_curated_2026_release_uses_2025_recordings():
    from pathlib import Path

    catalog = load_catalog(Path("datasets/related-2026/manifest.json"))
    assert catalog["publication_date"] == "2026-01-12"
    assert catalog["n_trials"] == 1471
    assert [session["session"] for session in catalog["sessions"]] == [
        "t18.2025.01.14",
        "t18.2025.01.15",
        "t18.2025.01.21",
        "t18.2025.01.22",
        "t18.2025.02.04",
        "t18.2025.02.05",
    ]
    assert all(s["recording_date"].startswith("2025-") for s in catalog["sessions"])
    assert catalog["neural_arrays_acquired"] is False


def test_explicit_recording_subset_guard_and_schema_validation(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {
                "recording_min_date": "2025-01-01",
                "publication_date": "2026-01-01",
                "sessions_csv": "sessions.csv",
            }
        )
    )
    rows = tmp_path / "sessions.csv"
    for content in (
        "t18.2024.01.01,2024-01-01,1",
        "t18.2025.01.01,2026-01-01,1",
        "t18.2025.01.01,2025-01-01,0",
        "",
    ):
        rows.write_text("session,recording_date,n_trials\n" + content)
        with pytest.raises(ValueError):
            load_catalog(path)


def test_publication_year_allows_older_recordings_and_rejects_older_releases(tmp_path):
    path = tmp_path / "manifest.json"
    catalog = {
        "publication_date": "2026-03-04",
        "publication_min_year": 2025,
        "sessions_csv": "sessions.csv",
    }
    path.write_text(json.dumps(catalog))
    (tmp_path / "sessions.csv").write_text(
        "session,recording_date,n_trials\nt17.2024.03.26,2024-03-26,200\n"
    )
    assert load_catalog(path)["n_trials"] == 200
    catalog["publication_date"] = "2024-03-04"
    path.write_text(json.dumps(catalog))
    with pytest.raises(ValueError, match="publication-year"):
        load_catalog(path)


def test_archive_verification_and_cli(tmp_path, capsys):
    archive = tmp_path / "Data.zip"
    archive.write_bytes(b"fixture")
    asset = {"size": 7, "sha256": hashlib.sha256(b"fixture").hexdigest()}
    verify_archive(archive, asset)
    for bad in (asset | {"size": 0}, asset | {"sha256": "0" * 64}):
        with pytest.raises(ValueError):
            verify_archive(archive, bad)
    path = tmp_path / "manifest.json"
    path.write_text(
        json.dumps(
            {"recording_min_date": "2025-01-01", "sessions_csv": "sessions.csv", "asset": asset}
        )
    )
    (tmp_path / "sessions.csv").write_text(
        "session,recording_date,n_trials\nt18.2025.01.01,2025-01-01,1\n"
    )
    main(["--catalog", str(path)])
    assert '"n_trials": 1' in capsys.readouterr().out
    main(["--catalog", str(path), "--archive", str(archive)])
    assert '"archive_verified": true' in capsys.readouterr().out
