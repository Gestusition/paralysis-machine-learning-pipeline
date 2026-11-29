import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from paralysis_pipeline import pipeline, voice
from paralysis_pipeline.data import DataValidationError
from paralysis_pipeline.representations import open_dataset


@pytest.fixture
def prepared_voice(voice_source, tmp_path):
    archive, manifest = voice_source
    root = tmp_path / "prepared"
    report = voice.prepare(archive, root, manifest)
    return root, report


def test_2026_preparation_preserves_source_and_uses_cue_targets(prepared_voice, voice_source):
    root, report = prepared_voice
    archive, _ = voice_source
    assert report["n_sessions"] == 5 and report["n_trials"] == 10
    assert report["split_counts"] == {"train": 6, "val": 2, "test": 2}
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == report["asset"]["sha256"]
    assert report["publication_date"] == "2026-05-08"
    assert not list(root.rglob("brain2voice*"))
    with open_dataset(root / "full", root / "splits/splits.csv", "voice2026-float80") as ds:
        first = ds.load(ds.ids("train")[0])
        assert first.bin_ms == 80 and first.features.shape == (20, 512)
        np.testing.assert_allclose(first.features[:, :256], -0.246, atol=1e-6)
        np.testing.assert_allclose(first.features[:, 256:], 0.123, atol=1e-6)
        assert first.phonemes[-1] == 40
        assert first.session.startswith("t15.2023.")  # eligible by release year, not recording year
        assert set(ds.sessions(ds.ids("train"))).isdisjoint(ds.sessions(ds.ids("test")))
        assert ds.open_files <= ds.max_open_files
        provenance = pipeline.validate_experiment(
            ds, root / "splits/splits.csv", root / "metadata/trials.csv", "standard"
        )
        assert provenance["dataset"] == "t15-voice2026"
        assert provenance["source_release"]["publication_date"].startswith("2026")


@pytest.mark.parametrize("view", list(voice.VIEWS))
def test_controlled_views_share_trial_ids_and_use_original_float(prepared_voice, view):
    root, _ = prepared_voice
    with voice.VoiceDataset(
        root / "full", root / "splits/splits.csv", view, max_open_files=1
    ) as ds:
        trial = ds.load(ds.ids()[0])
        if "int8" in view:
            assert abs(trial.features[0, 0] + 0.2) < 1e-6
        else:
            assert abs(trial.features[0, 0] + 0.246) < 1e-6
        assert ds.info(trial.trial_id).n_bins == len(trial.features)


def test_source_integrity_and_lexicon_fail_closed(voice_source, tmp_path):
    archive, manifest = voice_source
    payload = json.loads(manifest.read_text())
    for field, value in (("size", 0), ("sha256", "0" * 64)):
        bad = payload | {"asset": payload["asset"] | {field: value}}
        manifest.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="SHA-256"):
            voice.prepare(archive, tmp_path / "bad", manifest)
        assert not (tmp_path / "bad").exists()
    for cue, lexicon in (
        ("", {}),
        ("missing", {}),
        ("word", {"word": [[]]}),
        ("word", {"word": [["BLANK"]]}),
    ):
        with pytest.raises(DataValidationError):
            voice.cue_targets(cue, lexicon)
    assert voice.cue_targets("Word!", {"word": [["W", "ER1", "D"]]}).tolist() == [36, 12, 9, 40]


def test_lazy_voice_schema_validation(prepared_voice):
    root, _ = prepared_voice
    path = next((root / "full").glob("*.h5"))
    with h5py.File(path, "r+") as file:
        group = file[next(iter(file))]
        group.attrs["trial"] = 999
    with pytest.raises(DataValidationError, match="identity"):
        voice.VoiceDataset(root / "full", root / "splits/splits.csv", "voice2026-float80")


def test_publication_guard_and_preparation_identity(prepared_voice, voice_source):
    root, _ = prepared_voice
    with open_dataset(root / "full", root / "splits/splits.csv", "voice2026-float80") as ds:
        with pytest.raises(ValueError, match="publication year"):
            pipeline.validate_experiment(
                ds,
                root / "splits/splits.csv",
                root / "metadata/trials.csv",
                "standard",
                publication_min_year=2027,
            )
    archive, manifest = voice_source
    with pytest.raises(FileExistsError):
        voice.prepare(archive, root, manifest)
    payload = json.loads(manifest.read_text())
    payload["publication_date"] = "2025-05-08"
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="2026"):
        voice.prepare(archive, root, manifest)


@pytest.mark.parametrize("damage", ["input_values", "metadata_bytes"])
def test_prepared_hashes_reject_changed_experiment_inputs(prepared_voice, damage):
    root, _ = prepared_voice
    if damage == "input_values":
        path = next((root / "full").glob("*.h5"))
        with h5py.File(path, "r+") as file:
            file[next(iter(file))]["features_float80"][0, 0] = 99.0
        expected = "verified 2026 source transform"
    else:
        path = root / "metadata/trials.csv"
        path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
        expected = "metadata/split tables"
    with open_dataset(root / "full", root / "splits/splits.csv", "voice2026-float80") as ds:
        with pytest.raises(ValueError, match=expected):
            pipeline.validate_experiment(
                ds, root / "splits/splits.csv", root / "metadata/trials.csv", "standard"
            )


def test_cue_repairs_are_explicit_and_unknown_words_do_not_disappear():
    assert voice.canonical_cue("He didn\ufffdt know.", {}) == "he didn't know"
    assert voice.canonical_cue("It's aking profits.", {"aking": "making"}) == "it's making profits"
    with pytest.raises(DataValidationError, match="absent"):
        voice.cue_targets("unknown", {})
    with pytest.raises(DataValidationError, match="MATLAB trial vector"):
        voice._cells(np.zeros((2, 2)), "cues")
    with pytest.raises(DataValidationError, match="MATLAB string"):
        voice._text(123)


@pytest.mark.parametrize("damage", ["feature_shape", "label_dtype", "header"])
def test_prepared_schema_corruption_fails_before_training(prepared_voice, damage):
    root, _ = prepared_voice
    path = next((root / "full").glob("*.h5"))
    with h5py.File(path, "r+") as file:
        group = file[next(iter(file))]
        if damage == "header":
            file.attrs["bin_ms"] = 20
        elif damage == "feature_shape":
            del group["features_float80"]
            group.create_dataset("features_float80", data=np.zeros((20, 511), np.float32))
        else:
            del group["phonemes"]
            group.create_dataset("phonemes", data=np.array([1], np.float32))
    with pytest.raises(DataValidationError):
        voice.VoiceDataset(root / "full", root / "splits/splits.csv", "voice2026-float80")


@pytest.mark.integration
def test_real_2026_interface_trains_and_freezes_identical_final_ids(prepared_voice, tmp_path):
    root, _ = prepared_voice
    plan = {
        "data": str(root / "full"),
        "splits": str(root / "splits/splits.csv"),
        "metadata": str(root / "metadata/trials.csv"),
        "representation": "voice2026-float80",
        "publication_min_year": 2026,
        "runs": [
            {
                "name": name,
                "model": {"architecture": name, "hidden": 8, "layers": 1},
                "training": {"epochs": 1, "threads": 1, "batch_size": 4},
            }
            for name in ("gru", "tomris-preview")
        ],
    }
    config = tmp_path / "plan.json"
    config.write_text(json.dumps(plan))
    training = tmp_path / "training"
    pipeline.train_plan(config, training)
    final = pipeline.compare(
        [],
        Path(plan["data"]),
        Path(plan["splits"]),
        Path(plan["metadata"]),
        tmp_path / "final",
        selection=training / "selection.json",
    )
    assert len(final["test_ids"]) == 2
    assert {r["provenance"]["dataset"] for r in final["results"].values()} == {"t15-voice2026"}
    assert len({r["test_ids_sha256"] for r in final["results"].values()}) == 1


def test_preparation_ignores_appledouble_files_on_external_drives(
    voice_source, tmp_path, monkeypatch
):
    archive, manifest = voice_source
    out = tmp_path / "exfat"
    write_csv = voice._write_csv

    def with_appledouble(path, rows):
        # macOS writes these companions next to new files on exFAT/FAT volumes.
        (out / "full" / "._t15.2023.08.11.h5").write_bytes(b"\x00\x05\x16\x07")
        write_csv(path, rows)

    monkeypatch.setattr(voice, "_write_csv", with_appledouble)
    report = voice.prepare(archive, out, manifest)
    assert report["files"] and not any(name.startswith("._") for name in report["files"])
