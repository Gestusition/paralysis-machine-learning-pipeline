from __future__ import annotations

import pickle
import random
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from paralysis_pipeline import build, data
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary


@pytest.fixture
def built(raw_root: Path, blocks_csv: Path, tmp_path: Path) -> Path:
    out = tmp_path / "b2t25"
    build.build(raw_root, out, blocks_csv, mini_sessions=[])
    return out


@pytest.fixture
def dataset(built: Path):
    with CompactDataset(built / "full", built / "splits" / "splits.csv") as ds:
        yield ds


@pytest.fixture
def array_reads(monkeypatch) -> list[str]:
    """Record every HDF5 dataset read (h5py Dataset.__getitem__), by dataset name."""
    reads: list[str] = []
    original = h5py.Dataset.__getitem__

    def recording(self, *args, **kwargs):
        reads.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", recording)
    return reads


def _trial_of(name: str) -> str:
    return name.strip("/").split("/")[0]


def test_index_is_built_without_reading_arrays(built: Path, array_reads) -> None:
    ds = CompactDataset(built / "full", built / "splits" / "splits.csv")
    assert len(ds) == 48
    assert array_reads == []
    info = ds.info("t15.2023.08.13_b01_t000")
    assert info.n_bins == 10 and info.labelled and info.source_split == "train"
    assert ds.open_files == 0


def test_loading_one_trial_reads_only_that_trial(dataset, array_reads) -> None:
    trial = dataset.load("t15.2024.03.08_b02_t001")
    assert {_trial_of(n) for n in array_reads} == {"t15.2024.03.08_b02_t001"}
    assert trial.features.dtype == np.float32 and trial.bin_ms == 80
    assert trial.phonemes is not None and trial.sentence


def test_fitting_on_train_never_reads_held_out_features(dataset, array_reads) -> None:
    train = dataset.ids("train")
    held_out = set(dataset.ids("test")) | set(dataset.ids("val"))
    assert train and held_out
    SessionStandardizer().fit(dataset.iter_trials(train))
    read = {_trial_of(n) for n in array_reads}
    assert read == set(train)
    assert not read & held_out


def test_ids_filter_by_split_protocol_and_session(dataset, built: Path) -> None:
    standard = {s: set(dataset.ids(s)) for s in ("train", "val", "test", "excluded")}
    assert sum(len(v) for v in standard.values()) == len(dataset)
    future = dataset.ids("test", protocol="chronological")
    assert future and all(t.startswith("t15.2025") for t in future)
    only = dataset.ids(sessions=["t15.2024.03.08"])
    assert len(only) == 16 and dataset.sessions(only) == ["t15.2024.03.08"]
    with pytest.raises(ValueError, match="unknown protocol"):
        dataset.ids("train", protocol="random")
    with pytest.raises(ValueError, match="pass splits_csv"):
        CompactDataset(built / "full").ids("train")


def test_iter_batches_loads_per_batch_with_stable_session_indices(dataset, array_reads) -> None:
    train = dataset.ids("train")
    vocab = SessionVocabulary.from_sessions(dataset.sessions(train))
    scaler = SessionStandardizer().fit(dataset.iter_trials(train))
    array_reads.clear()

    batches = list(dataset.iter_batches(train, 5, vocab, scaler, shuffle=True, seed=3))
    assert [b.features.shape[0] for b in batches] == [5] * (len(train) // 5) + (
        [len(train) % 5] if len(train) % 5 else []
    )
    first = batches[0]
    assert {_trial_of(n) for n in array_reads} == set(train)  # only train trials were read
    order = list(train)
    random.Random(3).shuffle(order)
    expected = scaler.transform([dataset.load(t) for t in order[:5]])
    np.testing.assert_allclose(
        first.features[0, : expected[0].features.shape[0]], expected[0].features
    )
    assert first.session_index.tolist() == [vocab.index(t.session) for t in expected]

    dropped = list(dataset.iter_batches(train, 5, vocab, drop_last=True))
    assert all(b.features.shape[0] == 5 for b in dropped)
    with pytest.raises(ValueError, match="batch_size"):
        next(dataset.iter_batches(train, 0, vocab))


def test_open_file_handles_are_bounded(built: Path) -> None:
    with CompactDataset(built / "full", max_open_files=1) as ds:
        for trial_id in ds.ids():
            ds.load(trial_id)
            assert ds.open_files <= 1
    assert ds.open_files == 0
    with pytest.raises(ValueError, match="max_open_files"):
        CompactDataset(built / "full", max_open_files=0)


def test_dataset_pickles_without_open_handles(dataset) -> None:
    dataset.load("t15.2023.08.13_b01_t000")
    assert dataset.open_files == 1
    clone = pickle.loads(pickle.dumps(dataset))
    assert clone.open_files == 0
    np.testing.assert_array_equal(
        clone.load("t15.2023.08.13_b01_t000").features,
        dataset.load("t15.2023.08.13_b01_t000").features,
    )
    clone.close()


def test_index_rejects_inconsistent_files(built: Path, tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    shutil.copytree(built / "full", broken)
    with h5py.File(broken / "t15.2023.08.13.h5", "r+") as file:
        file["t15.2023.08.13_b01_t000"].attrs["trial"] = 99
    with pytest.raises(data.DataValidationError, match="group name"):
        CompactDataset(broken)

    stray = tmp_path / "stray"
    shutil.copytree(built / "full", stray)
    with h5py.File(stray / "t15.2023.08.13.h5", "r+") as file:
        file.create_dataset("loose", data=[1])
    with pytest.raises(data.DataValidationError, match="expected a trial group"):
        CompactDataset(stray)


def test_index_rejects_duplicate_trials_and_incomplete_splits(built: Path, tmp_path) -> None:
    dup = tmp_path / "dup"
    shutil.copytree(built / "full", dup)
    shutil.copyfile(dup / "t15.2023.08.13.h5", dup / "t15.2023.08.14.h5")
    with pytest.raises(data.DataValidationError, match="duplicate trial id"):
        CompactDataset(dup)

    rows = (built / "splits" / "splits.csv").read_text().splitlines()
    partial = tmp_path / "splits.csv"
    partial.write_text("\n".join(rows[:-3]) + "\n")
    with pytest.raises(ValueError, match="missing from"):
        CompactDataset(built / "full", partial)


def test_split_reader_rejects_duplicate_rows_and_invalid_partitions(built, tmp_path):
    rows = (built / "splits/splits.csv").read_text().splitlines()
    duplicate = tmp_path / "duplicate.csv"
    # The conflicting last row used to silently replace the genuine assignment.
    fields = rows[1].split(",")
    fields[1] = "test"
    duplicate.write_text("\n".join([*rows, ",".join(fields)]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        CompactDataset(built / "full", duplicate)
    malformed = tmp_path / "malformed.csv"
    malformed.write_text("\n".join(rows).replace(",train,", ",trian,", 1) + "\n")
    with pytest.raises(ValueError, match="partition"):
        CompactDataset(built / "full", malformed)
    malformed.write_text("trial_id,split_standard\n")
    with pytest.raises(ValueError, match="columns"):
        CompactDataset(built / "full", malformed)


def test_unknown_partition_is_an_error(dataset):
    with pytest.raises(ValueError, match="partition"):
        dataset.ids("trian")


@pytest.mark.parametrize("kind", ["shape", "dtype", "source", "labels"])
def test_lazy_index_validates_schema_without_loading_arrays(built, kind, array_reads):
    with h5py.File(built / "full/t15.2023.08.13.h5", "r+") as file:
        group = file["t15.2023.08.13_b01_t000"]
        if kind in ("shape", "dtype"):
            del group["features"]
            shape, dtype = ((10,), np.int8) if kind == "shape" else ((10, 512), np.float32)
            group.create_dataset("features", shape=shape, dtype=dtype)
        elif kind == "source":
            group.attrs["source_split"] = "unknown"
        else:
            del group["phonemes"]
    with pytest.raises(data.DataValidationError):
        CompactDataset(built / "full")
    assert array_reads == []


def test_unlabelled_trials_may_be_absent_from_splits(raw_root: Path, tmp_path: Path) -> None:
    trials = data.read_raw_file(raw_root / "t15.2023.08.13" / "data_test.hdf5")
    data.write_compact_session(trials, tmp_path / "c" / "t15.2023.08.13.h5", bin_factor=4, scale=10)
    splits = tmp_path / "splits.csv"
    splits.write_text("trial_id,split_standard,split_chronological\n")
    ds = CompactDataset(tmp_path / "c", splits)
    assert ds.ids("test") == [] and len(ds.ids()) == 1


def test_iterating_batches_does_not_accumulate_trials(dataset, monkeypatch) -> None:
    """Only the current batch's trials stay alive while iterating."""
    import gc
    import weakref

    alive: list[weakref.ref] = []
    original = CompactDataset.load

    def tracking(self, trial_id):
        trial = original(self, trial_id)
        alive.append(weakref.ref(trial.features))
        return trial

    monkeypatch.setattr(CompactDataset, "load", tracking)
    ids = dataset.ids()
    vocab = SessionVocabulary.from_sessions(dataset.sessions(ids))
    labelled = [t for t in ids if dataset.info(t).labelled]
    peak = 0
    for _batch in dataset.iter_batches(labelled, 4, vocab):
        gc.collect()
        peak = max(peak, sum(ref() is not None for ref in alive))
    assert len(alive) == len(labelled) > 8
    assert peak <= 4  # never more than one batch of loaded feature arrays


def test_workflow_cli_reports_whole_process_memory(built: Path, capsys) -> None:
    from paralysis_pipeline import dataset as dataset_module

    assert dataset_module.peak_rss_bytes() > 0
    code = dataset_module.main(["--root", str(built), "--batch-size", "4", "--epochs", "2"])
    assert code == 0
    out = capsys.readouterr().out
    assert "48 trials indexed" in out
    assert "batch_size=4, workers=0, max_open_files=4, epochs=2" in out
    assert "peak RSS (whole process): baseline" in out
    report = dataset_module.run_workflow(built, 8, 1, 1, "chronological", log=[].append)
    assert report["train"] > 0 and report["test"] > 0
    assert report["epoch_rss_mib"] >= report["baseline_rss_mib"] > 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process-memory API")
def test_peak_rss_windows_reports_api_failure(monkeypatch) -> None:
    import ctypes
    from types import SimpleNamespace

    from paralysis_pipeline.dataset import peak_rss_bytes

    original_win_dll = ctypes.WinDLL

    def fail_get_memory(*args):
        ctypes.set_last_error(5)
        return 0

    def library(name, **kwargs):
        if name == "psapi":
            return SimpleNamespace(GetProcessMemoryInfo=fail_get_memory)
        return original_win_dll(name, **kwargs)

    monkeypatch.setattr(ctypes, "WinDLL", library)
    with pytest.raises(OSError) as error:
        peak_rss_bytes()
    assert error.value.winerror == 5
