import hashlib
import io
import json
import zipfile
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from paralysis_pipeline import pipeline, voice
from paralysis_pipeline.data import DataValidationError
from paralysis_pipeline.representations import open_dataset


@pytest.fixture
def voice_source(tmp_path):
    archive = tmp_path / "source.zip"
    # Distinct canonical cues permit a genuine whole-session holdout.
    sentences = ["hello there", "i am ready", "we go now", "you see me", "they are here"]
    with zipfile.ZipFile(archive, "w") as bundle:
        for day, sentence in zip((25, 34, 81, 193, 195), sentences, strict=True):
            power, crossings, cues = (np.empty((2, 1), dtype=object) for _ in range(3))
            for index in range(2):
                power[index, 0] = np.full((160, 256), 0.123 + index, dtype=np.float32)
                crossings[index, 0] = np.full((160, 256), -0.246 - index, dtype=np.float32)
                cues[index, 0] = sentence
            buffer = io.BytesIO()
            savemat(
                buffer,
                {
                    "spikepow_trials": power,
                    "threshcross_trials": crossings,
                    "cues": cues,
                    "participant": "T15",
                    "session": f"t15_day{day:03d}",
                    "neural_bin_size_ms": 10,
                    "trial_description": "copy task",
                },
            )
            bundle.writestr(
                f"t15_neural_data/t15_day{day:03d}/t15_day{day:03d}_neural_data.mat",
                buffer.getvalue(),
            )
        bundle.writestr("brain2voice_pretrained.h5", b"must never be imported")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "t15-voice2026",
                "version": "voice2026-v1",
                "publication_date": "2026-05-08",
                "source_bin_ms": 10,
                "asset": {
                    "size": archive.stat().st_size,
                    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                },
            }
        )
    )
    return archive, manifest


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
