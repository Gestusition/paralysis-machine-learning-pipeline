"""Frozen phoneme -> articulatory feature table for the Tomris-Hybrid factorized head.

The table is a fixed, versioned description of canonical ARPAbet phonemes. It is not
learned and not fitted on any partition; :data:`TABLE_SHA256` is recorded in every
Tomris-Hybrid checkpoint so a changed table cannot silently reuse old weights.

Feature dimensions ``0`` and ``1`` are reserved for the CTC blank and the word
boundary. Tier labels (manner, place, voicing) are deterministic maps of a phoneme
reference and keep its length, so tier CTC losses never change label lengths.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence

import numpy as np

from paralysis_pipeline.data import BLANK_ID, N_CLASSES, PHONEMES, WORD_BOUNDARY_ID

TABLE_VERSION = "articulatory-v1"

FEATURES: tuple[str, ...] = (
    "blank", "boundary",
    "bilabial", "labiodental", "dental", "alveolar", "postalveolar", "palatal", "velar",
    "glottal",
    "stop", "fricative", "affricate", "nasal", "approximant", "vowel",
    "voiced",
    "high", "mid", "low",
    "front", "central", "back",
    "rounded", "diphthong", "rhotic", "lateral",
)  # fmt: skip
N_ARTICULATORY = len(FEATURES)

# (place, manner, voiced, extra features). Vowels carry height/backness instead of place.
_CONSONANTS: dict[str, tuple[str, str, bool, tuple[str, ...]]] = {
    "P": ("bilabial", "stop", False, ()),
    "B": ("bilabial", "stop", True, ()),
    "M": ("bilabial", "nasal", True, ()),
    "W": ("bilabial", "approximant", True, ("velar", "rounded")),
    "F": ("labiodental", "fricative", False, ()),
    "V": ("labiodental", "fricative", True, ()),
    "TH": ("dental", "fricative", False, ()),
    "DH": ("dental", "fricative", True, ()),
    "T": ("alveolar", "stop", False, ()),
    "D": ("alveolar", "stop", True, ()),
    "N": ("alveolar", "nasal", True, ()),
    "S": ("alveolar", "fricative", False, ()),
    "Z": ("alveolar", "fricative", True, ()),
    "L": ("alveolar", "approximant", True, ("lateral",)),
    "R": ("postalveolar", "approximant", True, ("rhotic",)),
    "CH": ("postalveolar", "affricate", False, ()),
    "JH": ("postalveolar", "affricate", True, ()),
    "SH": ("postalveolar", "fricative", False, ()),
    "ZH": ("postalveolar", "fricative", True, ()),
    "Y": ("palatal", "approximant", True, ()),
    "K": ("velar", "stop", False, ()),
    "G": ("velar", "stop", True, ()),
    "NG": ("velar", "nasal", True, ()),
    "HH": ("glottal", "fricative", False, ()),
}
# (height, backness, extra features); every vowel is voiced.
_VOWELS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "AA": ("low", "back", ()),
    "AE": ("low", "front", ()),
    "AH": ("mid", "central", ()),
    "AO": ("mid", "back", ("rounded",)),
    "AW": ("low", "central", ("diphthong",)),
    "AY": ("low", "central", ("diphthong",)),
    "EH": ("mid", "front", ()),
    "ER": ("mid", "central", ("rhotic",)),
    "EY": ("mid", "front", ("diphthong",)),
    "IH": ("high", "front", ()),
    "IY": ("high", "front", ()),
    "OW": ("mid", "back", ("rounded", "diphthong")),
    "OY": ("mid", "back", ("rounded", "diphthong")),
    "UH": ("high", "back", ("rounded",)),
    "UW": ("high", "back", ("rounded",)),
}

PLACES = FEATURES[2:10]
MANNERS = FEATURES[10:16]


def phoneme_features(phoneme: str) -> frozenset[str]:
    if phoneme == "BLANK":
        return frozenset({"blank"})
    if phoneme == "|":
        return frozenset({"boundary"})
    if phoneme in _CONSONANTS:
        place, manner, voiced, extra = _CONSONANTS[phoneme]
        return frozenset({place, manner, *extra} | ({"voiced"} if voiced else set()))
    if phoneme in _VOWELS:
        height, backness, extra = _VOWELS[phoneme]
        return frozenset({"vowel", "voiced", height, backness, *extra})
    raise KeyError(f"no articulatory description for {phoneme!r}")


def feature_matrix() -> np.ndarray:
    """``M`` in {0, 1}^(41 x A): row c holds the features of CTC class c."""
    matrix = np.zeros((N_CLASSES, N_ARTICULATORY), dtype=np.float32)
    column = {name: i for i, name in enumerate(FEATURES)}
    for row, phoneme in enumerate(PHONEMES):
        for name in phoneme_features(phoneme):
            matrix[row, column[name]] = 1
    return matrix


def _table_digest() -> str:
    payload = {
        "version": TABLE_VERSION,
        "features": FEATURES,
        "phonemes": {p: sorted(phoneme_features(p)) for p in PHONEMES},
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


TABLE_SHA256 = _table_digest()

# Tier classes: index 0 is the tier blank, the last index the word boundary.
TIERS: dict[str, tuple[str, ...]] = {
    "manner": ("blank", *MANNERS, "boundary"),
    "place": ("blank", *PLACES, "vowel", "boundary"),
    "voicing": ("blank", "voiceless", "voiced", "boundary"),
}


def tier_class(tier: str, phoneme_id: int) -> int:
    """Deterministic tier class of a nonblank CTC phoneme class."""
    if phoneme_id == BLANK_ID or not 0 < phoneme_id < N_CLASSES:
        raise ValueError("tier labels are defined for nonblank phoneme classes only")
    classes = TIERS[tier]
    if phoneme_id == WORD_BOUNDARY_ID:
        return len(classes) - 1
    phoneme = PHONEMES[phoneme_id]
    features = phoneme_features(phoneme)
    if tier == "voicing":
        return classes.index("voiced" if "voiced" in features else "voiceless")
    if tier == "manner":
        return classes.index(next(m for m in MANNERS if m in features))
    if phoneme in _VOWELS:
        return classes.index("vowel")
    return classes.index(_CONSONANTS[phoneme][0])


def tier_lookup(tier: str) -> np.ndarray:
    """Vector mapping every CTC class to its tier class; blank maps to tier blank."""
    lookup = np.zeros(N_CLASSES, dtype=np.int64)
    for phoneme_id in range(1, N_CLASSES):
        lookup[phoneme_id] = tier_class(tier, phoneme_id)
    return lookup


def tier_labels(tier: str, phonemes: Sequence[int]) -> np.ndarray:
    lookup = tier_lookup(tier)
    return lookup[np.asarray(phonemes, dtype=np.int64)]


def tier_projection(tier: str) -> np.ndarray:
    """Fixed linear map from articulatory activations ``a_t`` to tier logits.

    Each tier class reads its own feature dimension; *voiceless* reads ``-voiced``.
    The map has no parameters, so tier CTCs regularize ``a_t`` itself.
    """
    classes = TIERS[tier]
    column = {name: i for i, name in enumerate(FEATURES)}
    projection = np.zeros((len(classes), N_ARTICULATORY), dtype=np.float32)
    for row, name in enumerate(classes):
        if name == "voiceless":
            projection[row, column["voiced"]] = -1
        else:
            projection[row, column[name]] = 1
    return projection
