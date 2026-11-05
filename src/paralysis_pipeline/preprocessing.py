"""Preprocessing that is either stateless or fitted on training trials only.

The released features are already z-scored online from the preceding 20 trials, so the
remaining nonstationarity is mostly between recording sessions (days). The
:class:`SessionStandardizer` removes per-session offsets using statistics learned from
training trials only; sessions never seen during fitting fall back to the pooled
training statistics instead of peeking at their own held-out data. Statistics are
accumulated one trial at a time, so fitting needs memory proportional to one trial rather
than to the whole training set.

Day-specific model layers need a stable session -> index mapping. Build one
:class:`SessionVocabulary` per experiment from the training trials, save it next to the
model, and pass it to every :func:`make_batch` call.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from paralysis_pipeline.data import DataValidationError, Trial, session_date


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


@dataclass
class _Moments:
    """Running count, mean and sum of squared deviations (Chan et al. parallel update)."""

    count: int = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None

    def add(self, features: np.ndarray) -> None:
        n_b = features.shape[0]
        mean_b = features.mean(axis=0, dtype=np.float64)
        m2_b = np.square(features - mean_b).sum(axis=0)
        if self.mean is None or self.m2 is None:
            self.count, self.mean, self.m2 = n_b, mean_b, m2_b
            return
        total = self.count + n_b
        delta = mean_b - self.mean
        self.mean = self.mean + delta * (n_b / total)
        self.m2 = self.m2 + m2_b + np.square(delta) * (self.count * n_b / total)
        self.count = total

    def stats(self, min_std: float) -> _Stats:
        assert self.mean is not None and self.m2 is not None
        std = np.maximum(np.sqrt(self.m2 / self.count), min_std)
        return _Stats(self.mean.astype(np.float32), std.astype(np.float32))


class SessionStandardizer:
    """Per-session, per-feature z-scoring fitted on training trials only."""

    def __init__(self, min_std: float = 1e-3) -> None:
        self.min_std = min_std
        self._sessions: dict[str, _Stats] = {}
        self._pooled: _Stats | None = None

    @property
    def fitted_sessions(self) -> frozenset[str]:
        return frozenset(self._sessions)

    def fit(self, train_trials: Iterable[Trial]) -> SessionStandardizer:
        """Fit from training trials; any iterable works, so trials can be streamed lazily."""
        sessions: dict[str, _Moments] = {}
        pooled = _Moments()
        for trial in train_trials:
            sessions.setdefault(trial.session, _Moments()).add(trial.features)
            pooled.add(trial.features)
        if pooled.count == 0:
            raise ValueError("cannot fit on an empty training set")
        self._sessions = {s: m.stats(self.min_std) for s, m in sessions.items()}
        self._pooled = pooled.stats(self.min_std)
        return self

    def transform_trial(self, trial: Trial) -> Trial:
        if self._pooled is None:
            raise RuntimeError("SessionStandardizer must be fitted before transform")
        stats = self._sessions.get(trial.session, self._pooled)
        features = ((trial.features - stats.mean) / stats.std).astype(np.float32)
        return replace(trial, features=features)

    def transform(self, trials: Sequence[Trial]) -> list[Trial]:
        return [self.transform_trial(t) for t in trials]

    def to_json(self) -> str:
        """Portable train-only statistics saved with a decoder checkpoint."""
        if self._pooled is None:
            raise RuntimeError("cannot serialize an unfitted standardizer")
        stats = {
            s: {"mean": v.mean.tolist(), "std": v.std.tolist()} for s, v in self._sessions.items()
        }
        return json.dumps(
            {
                "min_std": self.min_std,
                "sessions": stats,
                "pooled": {"mean": self._pooled.mean.tolist(), "std": self._pooled.std.tolist()},
            }
        )

    @classmethod
    def from_json(cls, text: str) -> SessionStandardizer:
        """Restore statistics without fitting on inference or held-out trials."""
        payload = json.loads(text)
        result = cls(payload["min_std"])

        def parse(value: dict) -> _Stats:
            mean = np.asarray(value["mean"], dtype=np.float32)
            std = np.asarray(value["std"], dtype=np.float32)
            if (
                mean.shape != (512,)
                or std.shape != mean.shape
                or not np.isfinite(mean).all()
                or not np.isfinite(std).all()
                or (std <= 0).any()
            ):
                raise ValueError("invalid standardizer statistics")
            return _Stats(mean, std)

        result._sessions = {s: parse(v) for s, v in payload["sessions"].items()}
        result._pooled = parse(payload["pooled"])
        return result


class GlobalStandardizer(SessionStandardizer):
    """One pooled training z-score applied identically to every day, seen or unseen.

    Per-day statistics make training days look unlike unseen days (which fall back to
    pooled statistics). Tomris-Hybrid instead standardizes all days the same way and
    learns any day-specific correction from unlabelled context in the model.
    """

    def transform_trial(self, trial: Trial) -> Trial:
        if self._pooled is None:
            raise RuntimeError("GlobalStandardizer must be fitted before transform")
        features = ((trial.features - self._pooled.mean) / self._pooled.std).astype(np.float32)
        return replace(trial, features=features)

    def to_json(self) -> str:
        payload = json.loads(super().to_json())
        return json.dumps(payload | {"mode": "global", "sessions": {}})

    @classmethod
    def from_json(cls, text: str) -> GlobalStandardizer:
        if json.loads(text).get("mode") != "global":
            raise ValueError("not a global standardizer")
        restored = SessionStandardizer.from_json(text)
        result = cls(restored.min_std)
        result._pooled = restored._pooled
        return result


UNSEEN_POLICIES = ("error", "dedicated")


@dataclass(frozen=True)
class SessionVocabulary:
    """Fixed session -> index mapping shared by every batch of an experiment.

    ``unseen="error"`` rejects sessions that are not in the vocabulary. ``unseen="dedicated"``
    maps all of them to one extra index (``len(sessions)``) reserved for unseen days, for
    example the chronological test sessions; it never reuses another day's index.
    """

    sessions: tuple[str, ...]
    unseen: str = "error"
    _index: dict[str, int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.sessions:
            raise ValueError("a session vocabulary needs at least one session")
        if len(set(self.sessions)) != len(self.sessions):
            raise ValueError("duplicate sessions in vocabulary")
        for session in self.sessions:
            try:
                session_date(session)
            except DataValidationError as error:
                raise ValueError(str(error)) from error
        if self.unseen not in UNSEEN_POLICIES:
            raise ValueError(f"unseen must be one of {UNSEEN_POLICIES}")
        object.__setattr__(self, "sessions", tuple(self.sessions))
        object.__setattr__(self, "_index", {s: i for i, s in enumerate(self.sessions)})

    @classmethod
    def from_trials(cls, trials: Iterable[Trial], unseen: str = "error") -> SessionVocabulary:
        return cls.from_sessions((t.session for t in trials), unseen)

    @classmethod
    def from_sessions(cls, sessions: Iterable[str], unseen: str = "error") -> SessionVocabulary:
        """Build a sorted vocabulary from session names (e.g. a lazy index, no features)."""
        return cls(tuple(sorted(set(sessions))), unseen)

    @property
    def size(self) -> int:
        """Number of indices a day-specific layer needs."""
        return len(self.sessions) + (self.unseen == "dedicated")

    @property
    def unseen_index(self) -> int | None:
        return len(self.sessions) if self.unseen == "dedicated" else None

    def index(self, session: str) -> int:
        if session in self._index:
            return self._index[session]
        if self.unseen_index is None:
            raise KeyError(f"session {session!r} is not in the vocabulary")
        return self.unseen_index

    def to_json(self) -> str:
        return json.dumps({"sessions": list(self.sessions), "unseen": self.unseen}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> SessionVocabulary:
        payload = json.loads(text)
        return cls(tuple(payload["sessions"]), payload["unseen"])

    def save(self, path: Path | str) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> SessionVocabulary:
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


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
    """Index from ``vocabulary`` for day-specific layers."""
    vocabulary: SessionVocabulary


def make_batch(trials: Sequence[Trial], vocabulary: SessionVocabulary) -> Batch:
    """Pad labelled trials into one batch, indexing sessions with the experiment's vocabulary."""
    if not trials:
        raise ValueError("cannot batch zero trials")
    if any(t.phonemes is None for t in trials):
        raise ValueError("make_batch needs labelled trials")
    session_index = np.array([vocabulary.index(t.session) for t in trials], dtype=np.int64)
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
        session_index=session_index,
        vocabulary=vocabulary,
    )
