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


def _check_unique(refs: Sequence[TrialRef], *, allow_unassigned: bool = False) -> None:
    duplicates = [tid for tid, n in Counter(r.trial_id for r in refs).items() if n > 1]
    if duplicates:
        raise ValueError(f"duplicate trial ids: {duplicates[:5]}")
    allowed = {"train", "val", *(["unassigned"] if allow_unassigned else [])}
    bad = {r.source_split for r in refs} - allowed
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
    against = set(against)
    seen = {normalize_sentence(r.sentence) for r in refs if assignment[r.trial_id] in against}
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


INDEPENDENT_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "standard": (("train", "val"), ("train", "test"), ("val", "test")),
    "chronological": (
        ("train", "val"),
        ("calibration", "val"),
        ("train", "test"),
        ("val", "test"),
        ("calibration", "test"),
    ),
}
"""Partition pairs that must share no recording block and no normalised sentence."""

ALLOWED_SPLITS = {"standard": STANDARD_SPLITS, "chronological": CHRONOLOGICAL_SPLITS}


def check_no_leakage(refs: Sequence[TrialRef], assignment: dict[str, str], protocol: str) -> None:
    """Validate an assignment table and raise if dependent partitions overlap.

    The table must cover exactly the given trials with the protocol's partition names.
    Every pair in :data:`INDEPENDENT_PAIRS` must be disjoint in blocks and sentences. For
    the chronological protocol, every train/val session must precede every
    calibration/test session, so no future session is seen during training.
    """
    if protocol not in INDEPENDENT_PAIRS:
        raise ValueError(f"unknown protocol {protocol!r}")
    _check_unique(refs, allow_unassigned=True)
    by_id = {r.trial_id: r for r in refs}
    unknown = set(assignment) - set(by_id)
    missing = set(by_id) - set(assignment)
    if unknown or missing:
        raise ValueError(
            f"assignment does not match trials: {len(unknown)} unknown, {len(missing)} missing"
        )
    bad_names = set(assignment.values()) - set(ALLOWED_SPLITS[protocol])
    if bad_names:
        raise ValueError(f"invalid {protocol} partition names: {sorted(bad_names)}")

    members: dict[str, list[TrialRef]] = {}
    for trial_id, name in assignment.items():
        members.setdefault(name, []).append(by_id[trial_id])
    blocks = {n: {(r.session, r.block) for r in rs} for n, rs in members.items()}
    sentences = {n: {normalize_sentence(r.sentence) for r in rs} for n, rs in members.items()}
    for first, second in INDEPENDENT_PAIRS[protocol]:
        shared = blocks.get(first, set()) & blocks.get(second, set())
        if shared:
            raise ValueError(f"{first} and {second} share blocks: {sorted(shared)[:3]}")
        if sentences.get(first, set()) & sentences.get(second, set()):
            raise ValueError(f"{first} and {second} share sentences")

    if protocol == "chronological":
        past = [r.session for n in ("train", "val") for r in members.get(n, [])]
        future = [r.session for n in ("calibration", "test") for r in members.get(n, [])]
        if past and future and max(map(session_date, past)) >= min(map(session_date, future)):
            raise ValueError("chronological train/val sessions overlap future sessions")


def split_table(refs: Sequence[TrialRef], cutoff: date = DEFAULT_CUTOFF) -> list[dict[str, str]]:
    """Return one row per trial with both protocol assignments, after leakage checks."""
    standard = assign_standard(refs)
    chronological = assign_chronological(refs, cutoff)
    check_no_leakage(refs, standard, "standard")
    check_no_leakage(refs, chronological, "chronological")
    return [
        {
            "trial_id": r.trial_id,
            "split_standard": standard[r.trial_id],
            "split_chronological": chronological[r.trial_id],
        }
        for r in refs
    ]
