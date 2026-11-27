"""Seeded training augmentations, including coherent synthetic day transforms.

Every function takes an explicit :class:`numpy.random.Generator`. The trainer derives
one generator per optimizer step from ``(seed, step)``, so augmentation replays
bitwise after an interrupted run resumes.

A :class:`DayTransform` imitates a new recording day (channel gains, offsets, a
low-rank channel mixture and dead electrodes). The *same* transform is applied to the
target trial and to its unlabelled same-day context, so the Day-State Encoder can only
lower the CTC loss by inferring the transform from the context and inverting it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from paralysis_pipeline.data import N_FEATURES, ctc_min_frames


@dataclass(frozen=True)
class AugmentConfig:
    white_noise: float = 0.6
    channel_offset: float = 0.2
    random_walk: float = 0.02
    time_masks: int = 2
    max_mask_s: float = 0.5
    speed_min: float = 0.9
    speed_max: float = 1.1
    channel_dropout: float = 0.1
    day_gain: float = 0.2
    day_offset: float = 0.3
    day_mix: float = 0.1
    day_rank: int = 4
    dead_channel: float = 0.03
    day_transform_prob: float = 0.8

    def __post_init__(self) -> None:
        values = (
            self.white_noise,
            self.channel_offset,
            self.random_walk,
            self.max_mask_s,
            self.day_gain,
            self.day_offset,
            self.day_mix,
        )
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError("augmentation magnitudes must be finite and nonnegative")
        if self.time_masks < 0 or self.day_rank < 0:
            raise ValueError("time_masks and day_rank must be nonnegative")
        if not 0 < self.speed_min <= 1 <= self.speed_max:
            raise ValueError("speed range must contain 1 and be positive")
        for p in (self.channel_dropout, self.dead_channel, self.day_transform_prob):
            if not 0 <= p <= 1:
                raise ValueError("probabilities must be in [0, 1]")


NO_AUGMENTATION = AugmentConfig(
    white_noise=0,
    channel_offset=0,
    random_walk=0,
    time_masks=0,
    speed_min=1,
    speed_max=1,
    channel_dropout=0,
    day_transform_prob=0,
)


@dataclass(frozen=True)
class DayTransform:
    gain: np.ndarray
    offset: np.ndarray
    u: np.ndarray
    v: np.ndarray
    alive: np.ndarray

    @classmethod
    def identity(cls) -> DayTransform:
        return cls(
            np.ones(N_FEATURES, np.float32),
            np.zeros(N_FEATURES, np.float32),
            np.zeros((N_FEATURES, 0), np.float32),
            np.zeros((N_FEATURES, 0), np.float32),
            np.ones(N_FEATURES, np.float32),
        )

    @classmethod
    def sample(cls, rng: np.random.Generator, config: AugmentConfig) -> DayTransform:
        if rng.random() >= config.day_transform_prob:
            return cls.identity()
        rank = config.day_rank
        gain = np.exp(rng.normal(0, config.day_gain, N_FEATURES)).astype(np.float32)
        offset = rng.normal(0, config.day_offset, N_FEATURES).astype(np.float32)
        u = (config.day_mix * rng.normal(size=(N_FEATURES, rank))).astype(np.float32)
        v = (rng.normal(size=(N_FEATURES, rank)) / math.sqrt(N_FEATURES)).astype(np.float32)
        alive = (rng.random(N_FEATURES) >= config.dead_channel).astype(np.float32)
        return cls(gain, offset, u, v, alive)

    def apply(self, features: np.ndarray) -> np.ndarray:
        mixed = features + (features @ self.v) @ self.u.T if self.u.shape[1] else features
        return ((mixed * self.gain + self.offset) * self.alive).astype(np.float32)


def speed_perturb(features: np.ndarray, factor: float) -> np.ndarray:
    """Linear time resampling to ``round(T / factor)`` frames (factor > 1 is faster)."""
    frames = len(features)
    target = max(1, round(frames / factor))
    if target == frames:
        return features
    positions = np.linspace(0, frames - 1, target)
    left = np.floor(positions).astype(np.int64)
    right = np.minimum(left + 1, frames - 1)
    weight = (positions - left)[:, None].astype(np.float32)
    return (features[left] * (1 - weight) + features[right] * weight).astype(np.float32)


def augment_trial(
    features: np.ndarray,
    labels: np.ndarray,
    rng: np.random.Generator,
    config: AugmentConfig,
    *,
    bin_ms: int,
    output_stride: int,
) -> np.ndarray:
    """Noise, drift, masks, speed and channel dropout for one (already day-shifted) trial.

    Speed perturbation is rejected when the resampled trial would no longer have enough
    output frames for its CTC target, so augmentation never creates infeasible trials.
    """
    x = features.astype(np.float32, copy=True)
    factor = rng.uniform(config.speed_min, config.speed_max)
    if factor != 1:
        candidate = speed_perturb(x, factor)
        if -(-len(candidate) // output_stride) >= ctc_min_frames(labels):
            x = candidate
    frames = len(x)
    if config.white_noise:
        x += rng.normal(0, config.white_noise, x.shape).astype(np.float32)
    if config.channel_offset:
        x += rng.normal(0, config.channel_offset, (1, N_FEATURES)).astype(np.float32)
    if config.random_walk:
        steps = rng.normal(0, config.random_walk, x.shape).astype(np.float32)
        x += np.cumsum(steps, axis=0)
    max_mask = int(config.max_mask_s * 1000 / bin_ms)
    for _ in range(config.time_masks):
        width = int(rng.integers(0, max_mask + 1)) if max_mask else 0
        if width and width < frames:
            start = int(rng.integers(0, frames - width + 1))
            x[start : start + width] = 0
    if config.channel_dropout:
        x *= (rng.random(N_FEATURES) >= config.channel_dropout).astype(np.float32)
    return x
