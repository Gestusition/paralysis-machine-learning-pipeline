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


def test_make_batch_pads_features_and_labels() -> None:
    trials = [
        _trial("t15.2024.03.08", 0.0, steps=4, seed=0),
        _trial("t15.2023.08.13", 0.0, steps=7, seed=2),
    ]
    batch = preprocessing.make_batch(trials)
    assert batch.features.shape == (2, 7, N_FEATURES)
    assert batch.feature_lengths.tolist() == [4, 7]
    assert batch.label_lengths.tolist() == [1, 3]
    assert batch.labels.tolist() == [[1, 0, 0], [1, 2, 40]]
    assert np.all(batch.features[0, 4:] == 0)
    assert batch.sessions == ("t15.2023.08.13", "t15.2024.03.08")
    assert batch.session_index.tolist() == [1, 0]

    fixed = preprocessing.make_batch(trials, sessions=["t15.2024.03.08", "t15.2023.08.13"])
    assert fixed.session_index.tolist() == [0, 1]
    with pytest.raises(ValueError, match="zero"):
        preprocessing.make_batch([])
    with pytest.raises(ValueError, match="labelled"):
        preprocessing.make_batch([_trial("t15.2023.08.13", 0.0, labelled=False)])
