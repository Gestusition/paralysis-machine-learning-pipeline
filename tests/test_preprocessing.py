from __future__ import annotations

import numpy as np
import pytest

from paralysis_pipeline import preprocessing
from paralysis_pipeline.data import N_FEATURES, Trial


def _trial(
    session: str, value: float, steps: int = 6, labelled: bool = True, seed: int = 0
) -> Trial:
    rng = np.random.default_rng(seed)
    features = (value + rng.normal(size=(steps, N_FEATURES))).astype(np.float32)
    phonemes = np.array([1, 2, 40][: 1 + seed % 3], np.uint8) if labelled else None
    return Trial(session, 1, seed, "train", features, phonemes=phonemes, sentence="a")


def test_gaussian_smooth_preserves_constants_and_reduces_noise() -> None:
    constant = np.full((20, 3), 2.5, np.float32)
    np.testing.assert_allclose(preprocessing.gaussian_smooth(constant, 2.0), constant, rtol=1e-6)
    noise = np.random.default_rng(0).normal(size=(500, 4)).astype(np.float32)
    smoothed = preprocessing.gaussian_smooth(noise, 2.0, radius_bins=4)
    assert smoothed.shape == noise.shape
    assert smoothed.std() < noise.std() / 2
    with pytest.raises(ValueError):
        preprocessing.gaussian_smooth(noise, 0)


def test_session_standardizer_uses_training_statistics_only() -> None:
    train = [_trial("t15.2023.08.13", 5.0, seed=i) for i in range(3)]
    train += [_trial("t15.2024.03.08", -3.0, seed=10 + i) for i in range(3)]
    scaler = preprocessing.SessionStandardizer().fit(train)
    assert scaler.fitted_sessions == {"t15.2023.08.13", "t15.2024.03.08"}

    out = scaler.transform(train)
    for session in scaler.fitted_sessions:
        stacked = np.concatenate([t.features for t in out if t.session == session])
        np.testing.assert_allclose(stacked.mean(axis=0), 0, atol=1e-4)
        np.testing.assert_allclose(stacked.std(axis=0), 1, atol=1e-3)

    held_out = _trial("t15.2023.08.13", 100.0, seed=99)
    before = scaler.transform_trial(held_out).features.copy()
    scaler_again = preprocessing.SessionStandardizer().fit(train)
    np.testing.assert_array_equal(scaler_again.transform_trial(held_out).features, before)
    assert before.mean() > 10  # held-out shift is preserved, not re-centred on itself

    raw_unseen = _trial("t15.2025.03.14", 1.0, seed=50)
    pooled = np.concatenate([t.features for t in train]).astype(np.float64)
    expected = (raw_unseen.features - pooled.mean(axis=0)) / pooled.std(axis=0)
    unseen = scaler.transform_trial(raw_unseen)
    np.testing.assert_allclose(unseen.features, expected, rtol=1e-4, atol=1e-4)


def test_session_standardizer_errors() -> None:
    with pytest.raises(RuntimeError):
        preprocessing.SessionStandardizer().transform([_trial("t15.2023.08.13", 0.0)])
    with pytest.raises(ValueError):
        preprocessing.SessionStandardizer().fit([])


def _reference_stats(trials, min_std=1e-3):
    """The previous whole-dataset implementation, kept as the equivalence reference."""
    stacked = np.concatenate([t.features for t in trials]).astype(np.float64)
    return stacked.mean(axis=0), np.maximum(stacked.std(axis=0), min_std)


def test_incremental_statistics_match_whole_dataset_reference() -> None:
    rng = np.random.default_rng(3)
    trials = []
    for i, steps in enumerate([1, 3, 17, 250, 2]):  # unequal lengths, including one bin
        features = (rng.normal(size=(steps, N_FEATURES)) * (i + 1) + 1000 * i).astype(np.float32)
        features[:, 0] = 7.0  # constant feature -> min_std floor
        trials.append(Trial("t15.2023.08.13", 1, i, "train", features, sentence="a"))
    scaler = preprocessing.SessionStandardizer().fit(trials)
    mean, std = _reference_stats(trials)
    stats = scaler._sessions["t15.2023.08.13"]
    np.testing.assert_allclose(stats.mean, mean.astype(np.float32), rtol=1e-6)
    np.testing.assert_allclose(stats.std, std.astype(np.float32), rtol=1e-5)
    assert stats.std[0] == np.float32(1e-3)
    np.testing.assert_allclose(scaler._pooled.std, stats.std, rtol=1e-6)


def _labelled(session: str, steps: int, seed: int) -> Trial:
    return _trial(session, 0.0, steps=steps, seed=seed)


def test_make_batch_pads_features_and_labels() -> None:
    trials = [_labelled("t15.2024.03.08", 4, 0), _labelled("t15.2023.08.13", 7, 2)]
    vocab = preprocessing.SessionVocabulary.from_trials(trials)
    batch = preprocessing.make_batch(trials, vocab)
    assert batch.features.shape == (2, 7, N_FEATURES)
    assert batch.feature_lengths.tolist() == [4, 7]
    assert batch.label_lengths.tolist() == [1, 3]
    assert batch.labels.tolist() == [[1, 0, 0], [1, 2, 40]]
    assert np.all(batch.features[0, 4:] == 0)
    assert batch.vocabulary is vocab
    assert batch.session_index.tolist() == [1, 0]
    with pytest.raises(ValueError, match="zero"):
        preprocessing.make_batch([], vocab)
    with pytest.raises(ValueError, match="labelled"):
        preprocessing.make_batch([_trial("t15.2023.08.13", 0.0, labelled=False)], vocab)


def test_session_index_is_stable_across_batches_with_different_sessions() -> None:
    a, b, c = "t15.2023.08.13", "t15.2024.03.08", "t15.2024.07.19"
    vocab = preprocessing.SessionVocabulary.from_trials(
        [_labelled(s, 3, i) for i, s in enumerate([c, a, b])]
    )
    first = preprocessing.make_batch([_labelled(b, 3, 0)], vocab)
    second = preprocessing.make_batch([_labelled(c, 3, 1), _labelled(a, 3, 2)], vocab)
    assert first.session_index.tolist() == [1]  # b keeps its global index, not 0
    assert second.session_index.tolist() == [2, 0]
    assert vocab.size == 3 and vocab.unseen_index is None


def test_unseen_sessions_raise_or_use_a_dedicated_index() -> None:
    known = ("t15.2023.08.13", "t15.2024.03.08")
    future = _labelled("t15.2025.03.14", 3, 0)
    strict = preprocessing.SessionVocabulary(known)
    with pytest.raises(KeyError, match="not in the vocabulary"):
        preprocessing.make_batch([future], strict)
    dedicated = preprocessing.SessionVocabulary(known, unseen="dedicated")
    batch = preprocessing.make_batch([future, _labelled(known[1], 3, 1)], dedicated)
    assert batch.session_index.tolist() == [2, 1]
    assert dedicated.size == 3 and dedicated.unseen_index == 2


@pytest.mark.parametrize(
    ("sessions", "unseen", "message"),
    [
        ((), "error", "at least one"),
        (("t15.2023.08.13", "t15.2023.08.13"), "error", "duplicate"),
        (("t15.2023.08.13", "garbage"), "error", "invalid session"),
        (("t15.2023.08.13",), "nearest", "unseen must be"),
    ],
)
def test_session_vocabulary_rejects_invalid_mappings(sessions, unseen, message) -> None:
    with pytest.raises(ValueError, match=message):
        preprocessing.SessionVocabulary(sessions, unseen)


def test_session_vocabulary_round_trips_through_json(tmp_path) -> None:
    vocab = preprocessing.SessionVocabulary(("t15.2024.03.08", "t15.2023.08.13"), "dedicated")
    path = tmp_path / "sessions.json"
    vocab.save(path)
    loaded = preprocessing.SessionVocabulary.load(path)
    assert loaded == vocab
    assert loaded.index("t15.2023.08.13") == 1  # order is preserved, not re-sorted
