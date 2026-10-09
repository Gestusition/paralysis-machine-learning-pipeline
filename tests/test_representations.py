from pathlib import Path

import h5py
import numpy as np
import pytest

from paralysis_pipeline import data
from paralysis_pipeline.pipeline import compare, train_plan
from paralysis_pipeline.representations import RawDataset, open_dataset


@pytest.mark.parametrize("kind", ["float20", "int8_20", "int8_80"])
def test_views_preserve_trials_labels_and_exact_compaction(experiment, kind):
    _, plan = experiment
    raw = Path(plan["data"]).parent.parent / "raw"
    source = data.read_raw_file(raw / "t15.2023.08.13/data_train.hdf5")[0]
    with RawDataset(raw, plan["splits"], kind) as ds:
        trial = ds.load(source.trial_id)
        assert trial.trial_id == source.trial_id and trial.sentence == source.sentence
        np.testing.assert_array_equal(trial.phonemes, source.phonemes)
        expected = source.features
        if kind == "int8_80":
            expected = data.downsample(expected, 4)
        if kind != "float20":
            expected = data.dequantize(data.quantize(expected, 10), 10)
        np.testing.assert_array_equal(trial.features, expected)
        assert trial.bin_ms == (80 if kind == "int8_80" else 20)
        assert ds.info(trial.trial_id).n_bins == len(trial.features)
        assert ds.open_files == 1
    with open_dataset(plan["data"], plan["splits"]) as compact:
        with RawDataset(raw, plan["splits"], kind) as ds:
            assert set(ds.ids("train")) == set(compact.ids("train"))
            if kind == "int8_80":
                np.testing.assert_array_equal(
                    ds.load(source.trial_id).features, compact.load(source.trial_id).features
                )


def test_raw_index_never_reads_neural_arrays(experiment, monkeypatch):
    _, plan = experiment
    raw = Path(plan["data"]).parent.parent / "raw"

    def no_array_reads(*args, **kwargs):
        raise AssertionError("index must not read arrays")

    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_array_reads)
    with RawDataset(raw, plan["splits"], "float20", sessions=["t15.2023.08.13"]) as ds:
        assert ds.sessions(ds.ids()) == ["t15.2023.08.13"]
        assert ds.open_files == 0


def test_bad_raw_views_and_headers(experiment):
    _, plan = experiment
    raw = Path(plan["data"]).parent.parent / "raw"
    for kind, cache in (("bad", 4), ("float20", 0)):
        with pytest.raises(ValueError):
            RawDataset(raw, plan["splits"], kind, max_open_files=cache)
    with pytest.raises(ValueError, match="representation"):
        open_dataset(raw, plan["splits"], "bad")
    with pytest.raises(ValueError, match="no trials"):
        RawDataset(raw, plan["splits"], "float20", sessions=[])
    path = raw / "t15.2023.08.13/data_train.hdf5"
    with h5py.File(path, "r+") as file:
        file["trial_0000"].attrs["session"] = "t15.2023.08.14"
    with pytest.raises(data.DataValidationError, match="directory"):
        RawDataset(raw, plan["splits"], "float20")


@pytest.mark.integration
def test_three_representations_train_select_and_compare_on_identical_ids(experiment, tmp_path):
    import json

    path, plan = experiment
    plan["data"] = str(Path(plan["data"]).parent.parent / "raw")
    plan["sessions"] = ["t15.2023.08.13", "t15.2024.03.08", "t15.2025.03.14"]
    plan["runs"] = [
        {
            "name": kind,
            "representation": kind,
            "model": {"architecture": "gru", "hidden": 8, "layers": 1},
            "training": {"epochs": 1, "threads": 1, "batch_size": 32},
        }
        for kind in ("float20", "int8_20", "int8_80")
    ]
    path.write_text(json.dumps(plan))
    result = train_plan(path, tmp_path / "training")
    assert len(result["selected"]) == 3
    comparison = compare(
        [tmp_path / "training" / kind for kind in result["selected"]],
        Path(plan["data"]),
        Path(plan["splits"]),
        Path(plan["metadata"]),
        tmp_path / "comparison",
        sessions=plan["sessions"],
    )
    metrics = list(comparison["results"].values())
    assert len({m["test_ids_sha256"] for m in metrics}) == 1
    assert [m["provenance"]["bin_ms"] for m in metrics] == [20, 20, 80]
    assert all(m["provenance"]["dropped_trials"] == [] for m in metrics)
