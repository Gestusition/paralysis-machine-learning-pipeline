from __future__ import annotations

from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from paralysis_pipeline import data, split


def _refs(raw_root: Path) -> list[split.TrialRef]:
    return [
        split.TrialRef.from_trial(trial)
        for _, trials in data.iter_raw_sessions(raw_root)
        for trial in trials
    ]


def _ref(session: str, block: int, trial: int, source: str, sentence: str) -> split.TrialRef:
    return split.TrialRef(f"{session}_b{block:02d}_t{trial:03d}", session, block, source, sentence)


def test_normalize_sentence_ignores_case_and_punctuation() -> None:
    assert split.normalize_sentence("  Hello,  World! It's ") == "hello world it's"


def test_from_trial_requires_label() -> None:
    trial = data.Trial("t15.2023.08.13", 1, 0, "test", np.zeros((2, data.N_FEATURES)))
    with pytest.raises(ValueError, match="unlabelled"):
        split.TrialRef.from_trial(trial)


def test_choose_val_blocks_keeps_a_training_block_per_session(raw_root: Path) -> None:
    refs = _refs(raw_root)
    chosen = split.choose_val_blocks(refs, fraction=0.9, seed=1)
    per_session = Counter(session for session, _ in chosen)
    assert all(n <= 2 for n in per_session.values())
    assert chosen == split.choose_val_blocks(refs, fraction=0.9, seed=1)
    with pytest.raises(ValueError):
        split.choose_val_blocks(refs, fraction=1.0)


def test_standard_split_uses_official_val_as_test_without_leakage(raw_root: Path) -> None:
    refs = _refs(raw_root)
    assignment = split.assign_standard(refs, fraction=0.3)
    by_id = {r.trial_id: r for r in refs}
    counts = Counter(assignment.values())
    assert counts["test"] == 9
    assert counts["val"] > 0
    excluded = [by_id[t] for t, s in assignment.items() if s == "excluded"]
    assert {r.source_split for r in excluded} == {"val"}
    assert all(by_id[t].source_split == "val" for t, s in assignment.items() if s == "test")
    split.check_no_leakage(refs, assignment, "standard")


def test_chronological_split_holds_out_future_sessions(raw_root: Path) -> None:
    refs = _refs(raw_root)
    assignment = split.assign_chronological(refs, cutoff=date(2025, 1, 1), fraction=0.3)
    future = {s for t, s in assignment.items() if t.startswith("t15.2025")}
    assert future == {"calibration", "test", "excluded"}
    # A future test sentence repeated in calibration keeps the test trial.
    assert assignment["t15.2025.03.14_b09_t003"] == "test"
    assert assignment["t15.2025.03.14_b01_t000"] == "excluded"
    past = {s for t, s in assignment.items() if not t.startswith("t15.2025")}
    assert past <= {"train", "val", "unused", "excluded"}
    split.check_no_leakage(refs, assignment, "chronological")
    with pytest.raises(ValueError, match="both sides"):
        split.assign_chronological(refs, cutoff=date(2030, 1, 1))


def test_val_trials_repeating_training_sentences_are_excluded() -> None:
    s = "t15.2023.08.13"
    refs = [
        _ref(s, 1, 0, "train", "a b"),
        _ref(s, 2, 0, "train", "A, b!"),
        _ref(s, 2, 1, "train", "c d"),
    ]
    assignment = split.assign_standard(refs, fraction=0.5, seed=0)
    assert sorted(assignment.values()) in (
        ["excluded", "train", "train"],
        ["train", "train", "val"],
    )
    assert "val" not in assignment.values() or assignment[refs[2].trial_id] == "val"


def test_split_input_validation() -> None:
    s = "t15.2023.08.13"
    duplicate = [_ref(s, 1, 0, "train", "a"), _ref(s, 1, 0, "train", "b")]
    with pytest.raises(ValueError, match="duplicate"):
        split.assign_standard(duplicate)
    with pytest.raises(ValueError, match="labelled"):
        split.assign_standard([_ref(s, 1, 0, "test", "a")])
    with pytest.raises(ValueError, match="duplicate"):
        split.check_no_leakage(duplicate, {duplicate[0].trial_id: "train"}, "standard")


def test_overlap_exclusion_accepts_one_shot_partition_iterables():
    s = "t15.2025.03.14"
    refs = [
        _ref(s, 1, 0, "train", "same"),
        _ref(s, 2, 0, "train", "unique"),
        _ref(s, 3, 0, "val", "same"),
    ]
    assignment = {r.trial_id: p for r, p in zip(refs, ("train", "val", "test"), strict=True)}
    split._exclude_overlaps(refs, assignment, "test", iter(["train", "val"]))
    assert assignment[refs[-1].trial_id] == "excluded"


def _table(refs, *names):
    return {r.trial_id: n for r, n in zip(refs, names, strict=True)}


def test_check_no_leakage_detects_shared_blocks_and_sentences() -> None:
    s = "t15.2023.08.13"
    refs = [_ref(s, 1, 0, "train", "a"), _ref(s, 1, 1, "train", "b"), _ref(s, 2, 0, "val", "a")]
    with pytest.raises(ValueError, match="train and test share blocks"):
        split.check_no_leakage(refs, _table(refs, "train", "test", "excluded"), "standard")
    with pytest.raises(ValueError, match="train and test share sentences"):
        split.check_no_leakage(refs, _table(refs, "train", "excluded", "test"), "standard")


def test_check_no_leakage_compares_validation_with_test() -> None:
    s = "t15.2023.08.13"
    refs = [_ref(s, 1, 0, "train", "a"), _ref(s, 2, 0, "val", "b"), _ref(s, 2, 1, "val", "c")]
    with pytest.raises(ValueError, match="val and test share blocks"):
        split.check_no_leakage(refs, _table(refs, "train", "val", "test"), "standard")
    refs = [_ref(s, 1, 0, "train", "a"), _ref(s, 2, 0, "val", "b"), _ref(s, 3, 0, "val", "B!")]
    with pytest.raises(ValueError, match="val and test share sentences"):
        split.check_no_leakage(refs, _table(refs, "train", "val", "test"), "standard")


@pytest.mark.parametrize(
    ("table", "message"),
    [
        ({"t15.2023.08.13_b01_t000": "train"}, "1 missing"),
        (
            {"t15.2023.08.13_b01_t000": "train", "t15.2023.08.13_b02_t000": "test", "x": "val"},
            "1 unknown",
        ),
        (
            {"t15.2023.08.13_b01_t000": "train", "t15.2023.08.13_b02_t000": "holdout"},
            "invalid standard partition names",
        ),
        (
            {"t15.2023.08.13_b01_t000": "train", "t15.2023.08.13_b02_t000": "calibration"},
            "invalid standard partition names",
        ),
    ],
)
def test_check_no_leakage_rejects_malformed_assignments(table, message) -> None:
    s = "t15.2023.08.13"
    refs = [_ref(s, 1, 0, "train", "a"), _ref(s, 2, 0, "val", "b")]
    with pytest.raises(ValueError, match=message):
        split.check_no_leakage(refs, table, "standard")
    with pytest.raises(ValueError, match="unknown protocol"):
        split.check_no_leakage(refs, _table(refs, "train", "test"), "random")


def test_chronological_guard_rejects_future_sessions_in_training() -> None:
    refs = [
        _ref("t15.2025.03.14", 1, 0, "train", "a"),
        _ref("t15.2023.08.13", 1, 0, "train", "b"),
        _ref("t15.2024.03.08", 2, 0, "val", "c"),
    ]
    with pytest.raises(ValueError, match="overlap future sessions"):
        split.check_no_leakage(refs, _table(refs, "train", "calibration", "test"), "chronological")
    split.check_no_leakage(refs, _table(refs, "test", "train", "val"), "chronological")


def test_split_table_has_both_protocols(raw_root: Path) -> None:
    refs = _refs(raw_root)
    rows = split.split_table(refs)
    assert len(rows) == len(refs)
    assert set(rows[0]) == {"trial_id", "split_standard", "split_chronological"}
    assert {r["split_standard"] for r in rows} <= set(split.STANDARD_SPLITS)
    assert {r["split_chronological"] for r in rows} <= set(split.CHRONOLOGICAL_SPLITS)
