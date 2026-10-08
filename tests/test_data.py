from __future__ import annotations

from datetime import date
from pathlib import Path

import h5py
import numpy as np
import pytest

from paralysis_pipeline import data


def test_feature_layout_orders_feature_types_then_arrays() -> None:
    layout = data.feature_layout()
    assert len(layout) == data.N_FEATURES
    assert layout[0] == {
        "feature_index": 0,
        "feature_type": "threshold_crossings",
        "array": "ventral_6v",
        "electrode": 0,
        "array_channel": 0,
    }
    assert layout[64]["array"] == "area_4"
    assert layout[256]["feature_type"] == "spike_band_power"
    assert layout[511]["array"] == "dorsal_6v"
    assert layout[511]["array_channel"] == 63


def test_phoneme_table_and_session_dates() -> None:
    assert data.N_CLASSES == 41
    assert data.PHONEMES[data.BLANK_ID] == "BLANK"
    assert data.PHONEMES[data.WORD_BOUNDARY_ID] == "|"
    assert data.phonemes_to_text([20, 40]) == "K |"
    assert data.session_date("t15.2023.08.11") == date(2023, 8, 11)
    assert data.post_implant_day("t15.2023.08.11") == 25
    with pytest.raises(data.DataValidationError):
        data.session_date("2023.08.11")


def test_read_raw_file_returns_labelled_and_unlabelled_trials(raw_root: Path) -> None:
    train = data.read_raw_file(raw_root / "t15.2023.08.13" / "data_train.hdf5")
    assert len(train) == 12
    first = train[0]
    assert first.trial_id == "t15.2023.08.13_b01_t000"
    assert first.features.shape == (40, data.N_FEATURES)
    assert first.features.dtype == np.float32
    assert first.is_labelled and first.sentence == "session 0 block 1 sentence 0"
    assert len(first.phonemes) == 18

    test = data.read_raw_file(raw_root / "t15.2023.08.13" / "data_test.hdf5")
    assert [t.is_labelled for t in test] == [False]
    assert test[0].source_split == "test"


def _set_labels(group, ids, seq_len) -> None:
    del group["seq_class_ids"]
    group.create_dataset("seq_class_ids", data=ids)
    group.attrs["seq_len"] = seq_len


def _drop_all_labels(group) -> None:
    del group["seq_class_ids"]
    del group.attrs["seq_len"]
    del group.attrs["sentence_label"]


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda g: g.attrs.__delitem__("block_num"), "missing attribute 'block_num'"),
        (lambda g: g.attrs.__delitem__("session"), "missing attribute 'session'"),
        (lambda g: g.attrs.__setitem__("trial_num", 1.5), "must be an integer"),
        (lambda g: g.attrs.__setitem__("block_num", -1), "must be >= 0"),
        (lambda g: g.__delitem__("input_features"), "missing input_features"),
        (lambda g: g.attrs.__setitem__("n_time_steps", 3), "n_time_steps"),
        (lambda g: g.attrs.__setitem__("session", "bad"), "invalid session"),
        (lambda g: g.attrs.__delitem__("seq_len"), "must all be present"),
        (lambda g: g.__delitem__("seq_class_ids"), "must all be present"),
        (_drop_all_labels, "train trial without labels"),
        (lambda g: g.attrs.__setitem__("seq_len", 0), "must be >= 1"),
        (lambda g: g.attrs.__setitem__("sentence_label", "   "), "empty sentence"),
        # Regression cases from review: invalid values must not be narrowed into range.
        (lambda g: _set_labels(g, np.array([257], np.int32), 1), "outside"),
        (lambda g: _set_labels(g, np.array([1.9], np.float32), 1), "must be integers"),
        (lambda g: _set_labels(g, np.array([1, 2], np.int32), 99), "exceeds 2 labels"),
        (lambda g: _set_labels(g, np.array([1, 2], np.int32), -1), "must be >= 1"),
        (lambda g: _set_labels(g, np.array([1, 2], np.int32), np.float64(1.0)), "integer"),
        (lambda g: _set_labels(g, np.array([1, 2, 0], np.int32), 1), "after seq_len"),
        (lambda g: _set_labels(g, np.ones((2, 2), np.int32), 1), "must be 1-D"),
    ],
)
def test_read_raw_file_rejects_schema_violations(raw_root: Path, mutate, message: str) -> None:
    path = raw_root / "t15.2023.08.13" / "data_train.hdf5"
    with h5py.File(path, "r+") as file:
        mutate(file["trial_0000"])
    with pytest.raises(data.DataValidationError, match=message):
        data.read_raw_file(path)


def test_read_raw_file_accepts_zero_padding_after_seq_len(raw_root: Path) -> None:
    path = raw_root / "t15.2023.08.13" / "data_train.hdf5"
    with h5py.File(path, "r+") as file:
        _set_labels(file["trial_0000"], np.array([5, 40, 0, 0], np.int64), 2)
    trial = data.read_raw_file(path)[0]
    assert trial.phonemes.tolist() == [5, 40]
    assert trial.phonemes.dtype == np.uint8


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (np.zeros((5, 3), np.float32), "expected"),
        (np.zeros((0, data.N_FEATURES), np.float32), "empty trial"),
        (np.full((5, data.N_FEATURES), np.nan, np.float32), "non-finite"),
    ],
)
def test_read_raw_file_rejects_bad_features(tmp_path: Path, make_raw, features, message) -> None:
    path = make_raw(tmp_path / "s" / "data_test.hdf5", "t15.2023.08.13", [(1, 0, None, 5)])
    with h5py.File(path, "r+") as file:
        del file["trial_0000/input_features"]
        file["trial_0000"].create_dataset("input_features", data=features)
        file["trial_0000"].attrs["n_time_steps"] = max(features.shape[0], 1)
    with pytest.raises(data.DataValidationError, match=message):
        data.read_raw_file(path)


def test_read_raw_file_rejects_out_of_range_phonemes_and_unknown_split(
    raw_root: Path, tmp_path: Path
) -> None:
    path = raw_root / "t15.2023.08.13" / "data_train.hdf5"
    with h5py.File(path, "r+") as file:
        file["trial_0000/seq_class_ids"][0] = 0
    with pytest.raises(data.DataValidationError, match="outside"):
        data.read_raw_file(path)
    with pytest.raises(data.DataValidationError, match="unknown source split"):
        data.read_raw_file(path, source_split="holdout")


def test_raw_files_filters_splits_and_apple_double(raw_root: Path, tmp_path: Path) -> None:
    (raw_root / "t15.2023.08.13" / "._data_train.hdf5").write_bytes(b"junk")
    files = data.raw_files(raw_root)
    assert len(files) == 6
    assert all(p.stem in {"data_train", "data_val"} for p in files)
    with pytest.raises(FileNotFoundError):
        data.raw_files(tmp_path / "missing")


def test_downsample_averages_bins_and_keeps_partial_tail() -> None:
    features = np.arange(10, dtype=np.float32).reshape(5, 2)
    out = data.downsample(features, 2)
    np.testing.assert_allclose(out, [[1, 2], [5, 6], [8, 9]])
    assert data.downsample(features, 1) is features
    with pytest.raises(ValueError):
        data.downsample(features, 0)


def test_quantization_round_trip_error_is_bounded() -> None:
    values = np.linspace(-12, 12, 1001, dtype=np.float32)
    restored = data.dequantize(data.quantize(values, 10.0), 10.0)
    assert restored.dtype == np.float32
    assert np.abs(restored - values).max() <= 0.05 + 1e-6
    assert data.quantize(np.array([100.0]), 10.0)[0] == 127


def test_compact_round_trip(raw_root: Path, tmp_path: Path) -> None:
    session = raw_root / "t15.2023.08.13"
    trials = data.read_raw_file(session / "data_train.hdf5") + data.read_raw_file(
        session / "data_test.hdf5"
    )
    out = tmp_path / "compact" / "t15.2023.08.13.h5"
    data.write_compact_session(trials, out, bin_factor=4, scale=10.0)

    restored = data.read_compact_session(out)
    assert [t.trial_id for t in restored] == sorted(t.trial_id for t in trials)
    by_id = {t.trial_id: t for t in trials}
    for trial in restored:
        original = by_id[trial.trial_id]
        assert trial.bin_ms == 80
        assert trial.n_raw_steps == original.n_raw_steps
        expected = data.downsample(original.features, 4)
        assert np.abs(trial.features - np.clip(expected, -12.7, 12.7)).max() <= 0.05 + 1e-6
        if original.is_labelled:
            np.testing.assert_array_equal(trial.phonemes, original.phonemes)
            assert trial.sentence == original.sentence
        else:
            assert trial.phonemes is None and trial.sentence is None


def test_write_compact_session_validates_input(raw_root: Path, tmp_path: Path) -> None:
    trials = data.read_raw_file(raw_root / "t15.2023.08.13" / "data_train.hdf5")
    other = data.read_raw_file(raw_root / "t15.2024.03.08" / "data_train.hdf5")
    out = tmp_path / "x.h5"
    with pytest.raises(ValueError, match="no trials"):
        data.write_compact_session([], out, bin_factor=4, scale=10.0)
    with pytest.raises(ValueError, match="one session"):
        data.write_compact_session(trials + other, out, bin_factor=4, scale=10.0)
    with pytest.raises(data.DataValidationError, match="duplicate"):
        data.write_compact_session(trials + trials[:1], out, bin_factor=4, scale=10.0)


@pytest.fixture
def compact_file(raw_root: Path, tmp_path: Path) -> Path:
    session = raw_root / "t15.2023.08.13"
    trials = data.read_raw_file(session / "data_train.hdf5")[:2] + data.read_raw_file(
        session / "data_test.hdf5"
    )
    path = tmp_path / "t15.2023.08.13.h5"
    data.write_compact_session(trials, path, bin_factor=4, scale=10.0)
    return path


LABELLED = "t15.2023.08.13_b01_t000"
UNLABELLED = "t15.2023.08.13_b09_t010"


def _replace(group, name, value) -> None:
    del group[name]
    group.create_dataset(name, data=value)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.attrs.__setitem__("format_version", 99), "version 99"),
        (lambda f: f.attrs.__delitem__("scale"), "missing file attribute 'scale'"),
        (lambda f: f.attrs.__setitem__("scale", 0.0), "positive and finite"),
        (lambda f: f.attrs.__setitem__("scale", np.nan), "positive and finite"),
        (lambda f: f.attrs.__setitem__("scale", "10"), "must be a number"),
        (lambda f: f.attrs.__setitem__("bin_ms", 30), "multiple of 20"),
        (lambda f: f.attrs.__setitem__("bin_ms", 0), "must be >= 20"),
        (lambda f: f.attrs.__setitem__("session", "garbage"), "invalid session"),
        # Regression cases from review.
        (lambda f: _replace(f[LABELLED], "phonemes", np.array([0, 255], np.uint8)), "outside"),
        (lambda f: f[LABELLED].attrs.__setitem__("source_split", "garbage"), "unknown source"),
        (lambda f: _replace(f[LABELLED], "phonemes", np.array([1.0])), "must be integers"),
        (lambda f: _replace(f[LABELLED], "phonemes", np.array([], np.uint8)), "empty phoneme"),
        (lambda f: f[LABELLED].attrs.__delitem__("sentence"), "stored together"),
        (lambda f: f[LABELLED].attrs.__setitem__("sentence", " "), "empty sentence"),
        (lambda f: f[LABELLED].__delitem__("features"), "missing features"),
        (lambda f: f[LABELLED].attrs.__delitem__("block"), "missing attribute 'block'"),
        (lambda f: f[LABELLED].attrs.__delitem__("source_split"), "missing attribute"),
        (lambda f: f[LABELLED].attrs.__setitem__("trial", 7), "group name"),
        (lambda f: f[LABELLED].attrs.__setitem__("n_raw_steps", 1), "expected 1 from"),
        (lambda f: _replace(f[LABELLED], "features", np.zeros((10, 512))), "must be int8"),
        (lambda f: f[UNLABELLED].attrs.__setitem__("source_split", "val"), "without labels"),
        (lambda f: f.create_dataset("stray", data=[1]), "expected a trial group"),
    ],
)
def test_read_compact_session_rejects_corrupted_files(compact_file: Path, mutate, message) -> None:
    with h5py.File(compact_file, "r+") as file:
        mutate(file)
    with pytest.raises(data.DataValidationError, match=message):
        data.read_compact_session(compact_file)


def test_read_compact_session_accepts_valid_file(compact_file: Path) -> None:
    trials = data.read_compact_session(compact_file)
    assert [t.is_labelled for t in trials] == [True, True, False]


def test_load_compact_and_session_filter(raw_root: Path, tmp_path: Path) -> None:
    out = tmp_path / "compact"
    for session, trials in data.iter_raw_sessions(raw_root):
        data.write_compact_session(trials, out / f"{session}.h5", bin_factor=2, scale=10.0)
    (out / "._t15.2023.08.13.h5").write_bytes(b"junk")
    assert len(data.load_compact(out)) == 3 * 16
    only = data.load_compact(out, ["t15.2025.03.14"])
    assert {t.session for t in only} == {"t15.2025.03.14"}
    with pytest.raises(FileNotFoundError):
        data.compact_files(out, ["t15.1999.01.01"])


def test_iter_raw_sessions_detects_mislabelled_session(raw_root: Path) -> None:
    path = raw_root / "t15.2023.08.13" / "data_val.hdf5"
    with h5py.File(path, "r+") as file:
        file["trial_0000"].attrs["session"] = "t15.2024.03.08"
    with pytest.raises(data.DataValidationError, match="labelled with"):
        list(data.iter_raw_sessions(raw_root))


def test_ctc_min_frames_counts_repeated_labels() -> None:
    assert data.ctc_min_frames([1, 2, 3]) == 3
    assert data.ctc_min_frames([5, 5, 40, 5, 5, 5]) == 9
    assert data.ctc_min_frames([]) == 0


def test_compaction_error_separates_clipping_from_quantisation() -> None:
    features = np.zeros((8, 2), np.float32)
    features[:, 0] = 0.123  # quantised to 0.1 after averaging
    features[:4, 1] = 20.0  # averages to 20 -> beyond the int8 range at scale 10
    clipped, max_error = data.compaction_error(features, 4, 10.0)
    assert clipped == 1
    assert max_error == pytest.approx(0.023, abs=1e-6)
    assert data.compaction_error(np.full((4, 1), 50.0, np.float32), 1, 10.0) == (4, 0.0)


def test_max_ctc_stride_is_exact() -> None:
    for n_bins in range(1, 40):
        for frames in range(0, 12):
            expected = max(
                (s for s in range(1, n_bins + 1) if -(-n_bins // s) >= frames), default=0
            )
            assert data.max_ctc_stride(n_bins, frames) == expected, (n_bins, frames)
