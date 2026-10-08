"""Preprocessing that is either stateless or fitted on training trials only.

The released features are already z-scored online from the preceding 20 trials, so the
remaining nonstationarity is mostly between recording sessions (days). The
:class:`SessionStandardizer` removes per-session offsets using statistics learned from
training trials only; sessions never seen during fitting fall back to the pooled
training statistics instead of peeking at their own held-out data.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from paralysis_pipeline.data import Trial


def gaussian_smooth(
    features: np.ndarray, std_bins: float, radius_bins: int | None = None
) -> np.ndarray:
    """Centred (non-causal) Gaussian smoothing along time, applied to each feature."""
    if std_bins <= 0:
        raise ValueError("std_bins must be positive")
    radius = radius_bins if radius_bins is not None else max(1, int(np.ceil(3 * std_bins)))
    offsets = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (offsets / std_bins) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(features, ((radius, radius), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(kernel), axis=0)
    return (windows @ kernel).astype(np.float32)


@dataclass
class _Stats:
    mean: np.ndarray
    std: np.ndarray


def _stats(trials: Sequence[Trial], min_std: float) -> _Stats:
    stacked = np.concatenate([t.features for t in trials], axis=0).astype(np.float64)
    std = np.maximum(stacked.std(axis=0), min_std)
    return _Stats(stacked.mean(axis=0).astype(np.float32), std.astype(np.float32))


class SessionStandardizer:
    """Per-session, per-feature z-scoring fitted on training trials only."""

    def __init__(self, min_std: float = 1e-3) -> None:
        self.min_std = min_std
        self._sessions: dict[str, _Stats] = {}
        self._pooled: _Stats | None = None

    @property
    def fitted_sessions(self) -> frozenset[str]:
        return frozenset(self._sessions)

    def fit(self, train_trials: Sequence[Trial]) -> SessionStandardizer:
        if not train_trials:
            raise ValueError("cannot fit on an empty training set")
        by_session: dict[str, list[Trial]] = {}
        for trial in train_trials:
            by_session.setdefault(trial.session, []).append(trial)
        self._sessions = {s: _stats(ts, self.min_std) for s, ts in by_session.items()}
        self._pooled = _stats(train_trials, self.min_std)
        return self

    def transform_trial(self, trial: Trial) -> Trial:
        if self._pooled is None:
            raise RuntimeError("SessionStandardizer must be fitted before transform")
        stats = self._sessions.get(trial.session, self._pooled)
        features = ((trial.features - stats.mean) / stats.std).astype(np.float32)
        return replace(trial, features=features)

    def transform(self, trials: Sequence[Trial]) -> list[Trial]:
        return [self.transform_trial(t) for t in trials]


@dataclass(frozen=True)
class Batch:
    """Zero-padded arrays ready for a CTC model."""

    features: np.ndarray
    """(batch, max_time, 512) float32."""
    feature_lengths: np.ndarray
    labels: np.ndarray
    """(batch, max_label) int64, padded with 0 (the CTC blank)."""
    label_lengths: np.ndarray
    session_index: np.ndarray
    """Index into ``sessions`` for day-specific layers."""
    sessions: tuple[str, ...]


def make_batch(trials: Sequence[Trial], sessions: Sequence[str] | None = None) -> Batch:
    """Pad labelled trials into one batch; ``sessions`` fixes the session index order."""
    if not trials:
        raise ValueError("cannot batch zero trials")
    if any(t.phonemes is None for t in trials):
        raise ValueError("make_batch needs labelled trials")
    order = tuple(sessions) if sessions is not None else tuple(sorted({t.session for t in trials}))
    index = {s: i for i, s in enumerate(order)}
    feature_lengths = np.array([t.features.shape[0] for t in trials], dtype=np.int64)
    label_lengths = np.array([len(t.phonemes) for t in trials], dtype=np.int64)  # type: ignore[arg-type]
    features = np.zeros(
        (len(trials), feature_lengths.max(), trials[0].features.shape[1]), np.float32
    )
    labels = np.zeros((len(trials), label_lengths.max()), dtype=np.int64)
    for row, trial in enumerate(trials):
        features[row, : feature_lengths[row]] = trial.features
        labels[row, : label_lengths[row]] = trial.phonemes  # type: ignore[index]
    return Batch(
        features=features,
        feature_lengths=feature_lengths,
        labels=labels,
        label_lengths=label_lengths,
        session_index=np.array([index[t.session] for t in trials], dtype=np.int64),
        sessions=order,
    )
