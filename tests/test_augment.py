import numpy as np

from paralysis_pipeline.augment import (
    NO_AUGMENTATION,
    AugmentConfig,
    DayTransform,
    augment_trial,
    speed_perturb,
)
from paralysis_pipeline.data import N_FEATURES, ctc_min_frames


def test_day_transform_is_coherent_and_seeded():
    config = AugmentConfig(day_transform_prob=1.0, dead_channel=0.5)
    first = DayTransform.sample(np.random.default_rng(3), config)
    again = DayTransform.sample(np.random.default_rng(3), config)
    x = np.random.default_rng(0).normal(size=(10, N_FEATURES)).astype(np.float32)
    np.testing.assert_array_equal(first.apply(x), again.apply(x))
    # One transform, applied to target and context rows alike: row-wise identical.
    np.testing.assert_allclose(first.apply(x)[:3], first.apply(x[:3]), rtol=1e-6)
    assert (first.apply(x)[:, first.alive == 0] == 0).all()
    assert 0 < first.alive.mean() < 1


def test_identity_transform_and_probability_zero():
    x = np.random.default_rng(0).normal(size=(4, N_FEATURES)).astype(np.float32)
    np.testing.assert_array_equal(DayTransform.identity().apply(x), x)
    never = DayTransform.sample(np.random.default_rng(0), NO_AUGMENTATION)
    np.testing.assert_array_equal(never.apply(x), x)


def test_speed_perturb_lengths():
    x = np.arange(20, dtype=np.float32)[:, None].repeat(N_FEATURES, 1)
    assert len(speed_perturb(x, 1.25)) == 16
    assert len(speed_perturb(x, 0.8)) == 25
    assert speed_perturb(x, 1.0) is x
    np.testing.assert_allclose(speed_perturb(x, 0.8)[[0, -1], 0], [0, 19])


def test_augmentation_is_seeded_and_keeps_ctc_feasibility():
    labels = np.array([1, 2, 2, 3, 4], dtype=np.uint8)
    x = np.zeros((4 * ctc_min_frames(labels), N_FEATURES), dtype=np.float32)
    config = AugmentConfig(speed_min=0.9, speed_max=1.1)
    first = augment_trial(x, labels, np.random.default_rng(1), config, bin_ms=20, output_stride=4)
    again = augment_trial(x, labels, np.random.default_rng(1), config, bin_ms=20, output_stride=4)
    np.testing.assert_array_equal(first, again)
    for seed in range(20):
        out = augment_trial(
            x, labels, np.random.default_rng(seed), config, bin_ms=20, output_stride=4
        )
        assert -(-len(out) // 4) >= ctc_min_frames(labels)
    assert np.abs(first).sum() > 0
    clean = augment_trial(
        x, labels, np.random.default_rng(1), NO_AUGMENTATION, bin_ms=20, output_stride=4
    )
    np.testing.assert_array_equal(clean, x)


def test_time_masks_zero_a_span():
    x = np.ones((100, N_FEATURES), dtype=np.float32)
    config = AugmentConfig(
        white_noise=0,
        channel_offset=0,
        random_walk=0,
        speed_min=1,
        speed_max=1,
        channel_dropout=0,
        time_masks=3,
        max_mask_s=0.5,
    )
    out = augment_trial(
        x, np.array([1], np.uint8), np.random.default_rng(5), config, bin_ms=20, output_stride=4
    )
    assert (out.sum(1) == 0).any() and (out.sum(1) > 0).any()
