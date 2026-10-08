"""Train/validation/test split protocols with block- and sentence-level leakage control.

The official ``test`` files have no labels, so the official ``val`` files serve as our
held-out test set. Validation for model selection is carved from the official training
blocks (whole blocks, never single trials), and any held-out trial whose sentence also
occurs in a set it is evaluated against is excluded.

Two protocols are produced for every labelled trial:

``standard``
    ``train`` / ``val`` / ``test`` / ``excluded`` across all 45 sessions.
``chronological``
    Sessions before ``cutoff`` provide ``train`` / ``val``; later sessions provide a
    ``calibration`` pool (their official training blocks, for few-shot recalibration
    experiments) and ``test`` (their official val blocks). Calibration trials repeating a
    test sentence are excluded. Earlier official val trials are ``unused``. This
    measures how decoding holds up months after implantation.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

from paralysis_pipeline.data import Trial, session_date

SPLIT_SEED = 20261008
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_CUTOFF = date(2025, 1, 1)
STANDARD_SPLITS = ("train", "val", "test", "excluded")
CHRONOLOGICAL_SPLITS = ("train", "val", "calibration", "test", "excluded", "unused")
_NON_WORD = re.compile(r"[^a-z0-9' ]+")


@dataclass(frozen=True)
class TrialRef:
    """The fields of a labelled trial that split assignment depends on."""

    trial_id: str
    session: str
    block: int
    source_split: str
    sentence: str

    @classmethod
    def from_trial(cls, trial: Trial) -> TrialRef:
        if trial.sentence is None:
            raise ValueError(f"{trial.trial_id} is unlabelled and cannot be split")
        return cls(trial.trial_id, trial.session, trial.block, trial.source_split, trial.sentence)


def normalize_sentence(sentence: str) -> str:
    """Lower-case, drop punctuation and collapse whitespace for leakage comparison."""
    return " ".join(_NON_WORD.sub(" ", sentence.lower()).split())


def _check_unique(refs: Sequence[TrialRef]) -> None:
    duplicates = [tid for tid, n in Counter(r.trial_id for r in refs).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate trial ids: {duplicates[:5]}")
    bad = {r.source_split for r in refs} - {"train", "val"}
    if bad:
        raise ValueError(f"only labelled train/val source splits can be assigned, got {bad}")


def choose_val_blocks(
    refs: Sequence[TrialRef], fraction: float = DEFAULT_VAL_FRACTION, seed: int = SPLIT_SEED
) -> set[tuple[str, int]]:
    """Pick whole official-train blocks until ``fraction`` of their trials is reached.

    Every session keeps at least one training block, so session-specific model layers
    always see training data from each session.
    """
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    sizes = Counter((r.session, r.block) for r in refs if r.source_split == "train")
    blocks_left = Counter(session for session, _ in sizes)
    candidates = sorted(sizes)
    random.Random(seed).shuffle(candidates)
    target = fraction * sum(sizes.values())
    chosen: set[tuple[str, int]] = set()
    total = 0
    for session, block in candidates:
        if total >= target:
            break
        if blocks_left[session] > 1:
            chosen.add((session, block))
            blocks_left[session] -= 1
            total += sizes[(session, block)]
    return chosen


def _exclude_overlaps(
    refs: Sequence[TrialRef], assignment: dict[str, str], held_out: str, against: Iterable[str]
) -> None:
    seen = {normalize_sentence(r.sentence) for r in refs if assignment[r.trial_id] in set(against)}
    for r in refs:
        if assignment[r.trial_id] == held_out and normalize_sentence(r.sentence) in seen:
            assignment[r.trial_id] = "excluded"


def assign_standard(
    refs: Sequence[TrialRef], fraction: float = DEFAULT_VAL_FRACTION, seed: int = SPLIT_SEED
) -> dict[str, str]:
    _check_unique(refs)
    val_blocks = choose_val_blocks(refs, fraction, seed)
    assignment = {
        r.trial_id: (
            "test"
            if r.source_split == "val"
            else "val"
            if (r.session, r.block) in val_blocks
            else "train"
        )
        for r in refs
    }
    _exclude_overlaps(refs, assignment, "val", ["train"])
    _exclude_overlaps(refs, assignment, "test", ["train", "val"])
    return assignment


def assign_chronological(
    refs: Sequence[TrialRef],
    cutoff: date = DEFAULT_CUTOFF,
    fraction: float = DEFAULT_VAL_FRACTION,
    seed: int = SPLIT_SEED,
) -> dict[str, str]:
    _check_unique(refs)
    early = [r for r in refs if session_date(r.session) < cutoff]
    if not early or len(early) == len(refs):
        raise ValueError(f"cutoff {cutoff} must leave sessions on both sides")
    val_blocks = choose_val_blocks(early, fraction, seed)
    assignment: dict[str, str] = {}
    for r in refs:
        if session_date(r.session) >= cutoff:
            assignment[r.trial_id] = "calibration" if r.source_split == "train" else "test"
        elif r.source_split == "val":
            assignment[r.trial_id] = "unused"
        else:
            assignment[r.trial_id] = "val" if (r.session, r.block) in val_blocks else "train"
    _exclude_overlaps(refs, assignment, "val", ["train", "calibration"])
    _exclude_overlaps(refs, assignment, "test", ["train", "val"])
    # Future sessions repeat sentences within the same day; the calibration pool is
    # larger, so its repeats are dropped instead of shrinking the future test set.
    _exclude_overlaps(refs, assignment, "calibration", ["test"])
    return assignment


def check_no_leakage(
    refs: Sequence[TrialRef], assignment: dict[str, str], held_out: Iterable[str] = ("val", "test")
) -> None:
    """Raise if a held-out set shares a recording block or a sentence with training data."""
    by_id = {r.trial_id: r for r in refs}
    fit_sets = {"train", "calibration"}
    fit_refs = [by_id[tid] for tid, split in assignment.items() if split in fit_sets]
    fit_blocks = {(r.session, r.block) for r in fit_refs}
    fit_sentences = {normalize_sentence(r.sentence) for r in fit_refs}
    for name in held_out:
        held = [by_id[tid] for tid, split in assignment.items() if split == name]
        shared_blocks = {(r.session, r.block) for r in held} & fit_blocks
        if shared_blocks:
            raise ValueError(
                f"{name} shares blocks with training data: {sorted(shared_blocks)[:3]}"
            )
        if any(normalize_sentence(r.sentence) in fit_sentences for r in held):
            raise ValueError(f"{name} shares sentences with training data")


def split_table(refs: Sequence[TrialRef], cutoff: date = DEFAULT_CUTOFF) -> list[dict[str, str]]:
    """Return one row per trial with both protocol assignments, after leakage checks."""
    standard = assign_standard(refs)
    chronological = assign_chronological(refs, cutoff)
    check_no_leakage(refs, standard)
    check_no_leakage(refs, chronological)
    return [
        {
            "trial_id": r.trial_id,
            "split_standard": standard[r.trial_id],
            "split_chronological": chronological[r.trial_id],
        }
        for r in refs
    ]
