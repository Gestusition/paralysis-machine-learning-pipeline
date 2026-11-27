"""CTC decoding layers beyond greedy: prefix beam search, lexicon + word n-gram LM.

``D0`` greedy decoding stays in :mod:`paralysis_pipeline.evaluate` and defines the
*neural PER*. This module adds

* ``D1`` :func:`prefix_beam_search` with a validation-tuned blank penalty, and
* ``D2`` :func:`lexicon_beam_search`: a CTC prefix search constrained to a pronunciation
  trie, scored with an interpolated Kneser-Ney word n-gram LM. Decoded words are mapped
  back to phonemes with the *same frozen CMUdict rule* used for the references
  (first pronunciation, stress removed, word boundary after every word), which defines
  the *system PER*. WER is reported alongside.

Leakage guard: LM and lexicon text must be filtered with :func:`filter_heldout` against
the validation/test sentences before fitting; the filtered text hash is recorded.
"""

from __future__ import annotations

import functools
import gzip
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from paralysis_pipeline.data import BLANK_ID, PHONEMES, WORD_BOUNDARY_ID
from paralysis_pipeline.split import normalize_sentence

NEG_INF = float("-inf")
BOS, EOS, UNK = "<s>", "</s>", "<unk>"
_CLASSES = {p: i for i, p in enumerate(PHONEMES)}


def log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))


def _logadd(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    high, low = (a, b) if a > b else (b, a)
    return high + math.log1p(math.exp(low - high))


def _candidates(frame: np.ndarray, threshold: float, top_k: int) -> list[int]:
    order = np.argsort(-frame, kind="stable")[:top_k]
    return [int(c) for c in order if c != BLANK_ID and frame[c] >= threshold]


def _check_log_probs(log_probs: np.ndarray) -> None:
    if log_probs.ndim != 2 or log_probs.shape[1] != len(PHONEMES) or not len(log_probs):
        raise ValueError("log_probs must have shape (time, 41)")
    if not np.isfinite(log_probs).all():
        raise ValueError("decoding requires finite log-probabilities")


def prefix_beam_search(
    log_probs: np.ndarray,
    beam: int = 32,
    blank_penalty: float = 0.0,
    *,
    prune: float = -12.0,
    top_k: int = 12,
) -> list[int]:
    """Most probable collapsed label sequence; ``blank_penalty`` is subtracted from blank."""
    _check_log_probs(log_probs)
    if beam < 1:
        raise ValueError("beam must be positive")
    # prefix -> (log P ending in blank, log P ending in nonblank)
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}
    for frame in log_probs:
        blank = float(frame[BLANK_ID]) - blank_penalty
        tokens = _candidates(frame, prune, top_k)
        following: dict[tuple[int, ...], list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            total = _logadd(pb, pnb)
            entry = following[prefix]
            entry[0] = _logadd(entry[0], total + blank)
            last = prefix[-1] if prefix else None
            if last is not None:
                entry[1] = _logadd(entry[1], pnb + float(frame[last]))
            for token in tokens:
                extended = following[(*prefix, token)]
                source = pb if token == last else total
                extended[1] = _logadd(extended[1], source + float(frame[token]))
        ranked = sorted(following.items(), key=lambda kv: -_logadd(*kv[1]))[:beam]
        beams = {prefix: (pb, pnb) for prefix, (pb, pnb) in ranked}
    return list(max(beams.items(), key=lambda kv: _logadd(*kv[1]))[0])


def word_pronunciation(
    word: str, lexicon: Mapping[str, Sequence[Sequence[str]]]
) -> tuple[int, ...] | None:
    """Frozen reference rule: first pronunciation, stress removed; None if unusable."""
    entries = lexicon.get(word)
    if not entries or not entries[0]:
        return None
    ids = []
    for phone in entries[0]:
        phone = phone.rstrip("012")
        if phone not in _CLASSES or phone in ("BLANK", "|"):
            return None
        ids.append(_CLASSES[phone])
    return tuple(ids)


def words_to_phonemes(
    words: Sequence[str], pronunciations: Mapping[str, Sequence[int]]
) -> list[int]:
    result: list[int] = []
    for word in words:
        result.extend(pronunciations[word])
        result.append(WORD_BOUNDARY_ID)
    return result


@dataclass
class _Node:
    children: dict[int, int] = field(default_factory=dict)
    words: list[str] = field(default_factory=list)


class Lexicon:
    """Pronunciation trie over phoneme class IDs (word boundary excluded)."""

    def __init__(self, pronunciations: Mapping[str, Sequence[int]]) -> None:
        if not pronunciations:
            raise ValueError("lexicon needs at least one word")
        self.pronunciations = {w: tuple(p) for w, p in sorted(pronunciations.items())}
        self.nodes = [_Node()]
        for word, phones in self.pronunciations.items():
            if not phones or any(not 0 < p < WORD_BOUNDARY_ID for p in phones):
                raise ValueError(f"invalid pronunciation for {word!r}")
            node = 0
            for phone in phones:
                child = self.nodes[node].children.get(phone)
                if child is None:
                    child = len(self.nodes)
                    self.nodes[node].children[phone] = child
                    self.nodes.append(_Node())
                node = child
            self.nodes[node].words.append(word)

    @classmethod
    def build(
        cls,
        words: Iterable[str],
        lexicon: Mapping[str, Sequence[Sequence[str]]],
        overrides: Mapping[str, Sequence[str]] | None = None,
    ) -> Lexicon:
        merged = dict(lexicon)
        merged.update({w: [list(p)] for w, p in (overrides or {}).items()})
        pronunciations = {}
        for word in set(words):
            ids = word_pronunciation(word, merged)
            if ids is not None:
                pronunciations[word] = ids
        return cls(pronunciations)

    def __len__(self) -> int:
        return len(self.pronunciations)

    def digest(self) -> str:
        text = "\n".join(f"{w}\t{' '.join(map(str, p))}" for w, p in self.pronunciations.items())
        return hashlib.sha256(text.encode()).hexdigest()


class NGramLM:
    """Interpolated Kneser-Ney word n-gram model (natural-log probabilities)."""

    def __init__(self, order: int = 3, discount: float = 0.75) -> None:
        if order < 1 or not 0 < discount < 1:
            raise ValueError("order must be positive and discount in (0, 1)")
        self.order = order
        self.discount = discount
        self.vocabulary: set[str] = set()
        self._counts: list[Counter] = []
        self._context_totals: list[Counter] = []
        self._context_types: list[Counter] = []
        self._cache: dict[tuple[str, ...], float] = {}

    def fit(
        self,
        sentences: Iterable[Sequence[str]],
        *,
        min_count: int = 1,
        vocabulary: Iterable[str] | None = None,
    ) -> NGramLM:
        """Count n-grams in one streaming pass.

        ``vocabulary`` caps the word list (other words become ``<unk>``). ``min_count``
        prunes n-grams above unigrams whose (continuation) count is lower, *after* all
        continuation counts are derived, so pruning shrinks memory without distorting
        lower-order statistics; probabilities stay normalized because totals are
        computed from the kept tables.
        """
        if min_count < 1:
            raise ValueError("min_count must be positive")
        allowed = {sys.intern(w) for w in vocabulary} if vocabulary is not None else None
        highest: Counter = Counter()
        seen: set[str] = set()
        for words in sentences:
            if allowed is None:
                words = [sys.intern(w) for w in words]
            else:
                words = [w if w in allowed else UNK for w in words]
            seen.update(words)
            tokens = [BOS] * (self.order - 1) + words + [EOS]
            for i in range(self.order - 1, len(tokens)):
                highest[tuple(tokens[i - self.order + 1 : i + 1])] += 1
        if not highest:
            raise ValueError("cannot fit a language model on empty text")
        counts = [Counter() for _ in range(self.order)]
        for k in range(self.order - 1, 0, -1):
            source = highest if k == self.order - 1 else counts[k]
            for gram in source:
                counts[k - 1][gram[1:]] += 1  # continuation counts N1+(. w)
        counts[-1] = highest
        if min_count > 1:
            # Prune every order above unigrams; unigrams keep the full vocabulary.
            for k in range(1, self.order):
                counts[k] = Counter({g: c for g, c in counts[k].items() if c >= min_count})
        self.vocabulary = seen | {EOS, UNK}
        self._set_counts(counts)
        return self

    def _set_counts(self, counts: list[Counter]) -> None:
        self._counts = counts
        self._context_totals = [Counter() for _ in range(self.order)]
        self._context_types = [Counter() for _ in range(self.order)]
        for k, table in enumerate(counts):
            for gram, count in table.items():
                self._context_totals[k][gram[:-1]] += count
                self._context_types[k][gram[:-1]] += 1
        self._cache = {}

    @property
    def n_grams(self) -> list[int]:
        return [len(table) for table in self._counts]

    def save(self, path: Path | str, provenance: dict | None = None) -> None:
        """Compact gzip JSON: a word list plus n-grams as word-index lists."""
        if not self._counts:
            raise RuntimeError("fit the language model first")
        words = sorted(self.vocabulary | {BOS})
        index = {w: i for i, w in enumerate(words)}
        payload = {
            "format": "kneser-ney-1",
            "order": self.order,
            "discount": self.discount,
            "vocabulary": sorted(self.vocabulary),
            "words": words,
            "counts": [
                [[*(index[w] for w in gram), count] for gram, count in sorted(table.items())]
                for table in self._counts
            ],
            "provenance": provenance or {},
        }
        with gzip.open(path, "wt", encoding="utf-8") as file:
            json.dump(payload, file, separators=(",", ":"))

    @classmethod
    def load(cls, path: Path | str) -> tuple[NGramLM, dict]:
        with gzip.open(path, "rt", encoding="utf-8") as file:
            payload = json.load(file)
        if payload.get("format") != "kneser-ney-1":
            raise ValueError("not a saved Kneser-Ney language model")
        lm = cls(payload["order"], payload["discount"])
        words = [sys.intern(w) for w in payload["words"]]
        lm.vocabulary = set(payload["vocabulary"])
        lm._set_counts(
            [
                Counter({tuple(words[i] for i in row[:-1]): row[-1] for row in table})
                for table in payload["counts"]
            ]
        )
        return lm, payload["provenance"]

    def _probability(self, gram: tuple[str, ...]) -> float:
        k = len(gram) - 1
        if k < 0:
            return 1 / len(self.vocabulary)
        lower = self._probability(gram[1:]) if k else 1 / len(self.vocabulary)
        context = gram[:-1]
        total = self._context_totals[k].get(context, 0)
        if not total:
            return lower
        count = self._counts[k].get(gram, 0)
        backoff = self.discount * self._context_types[k][context] / total
        return max(count - self.discount, 0) / total + backoff * lower

    def log_prob(self, history: Sequence[str], word: str) -> float:
        if not self._counts:
            raise RuntimeError("fit the language model first")
        word = word if word in self.vocabulary else UNK
        padded = [BOS] * (self.order - 1) + list(history)
        gram = (*padded[len(padded) - self.order + 1 :], word) if self.order > 1 else (word,)
        if gram not in self._cache:
            self._cache[gram] = math.log(self._probability(gram))
        return self._cache[gram]

    def sentence_log_prob(self, words: Sequence[str]) -> float:
        history: list[str] = []
        total = 0.0
        for word in [*words, EOS]:
            total += self.log_prob(history, word)
            history.append(word)
        return total


@dataclass(frozen=True)
class LexiconDecoding:
    words: tuple[str, ...]
    phonemes: tuple[int, ...]
    score: float


def _accumulate(table: dict, state: tuple, pb: float, pnb: float, lm_total: float) -> None:
    entry = table.get(state)
    if entry is None:
        table[state] = [pb, pnb, lm_total]
    else:
        entry[0] = _logadd(entry[0], pb)
        entry[1] = _logadd(entry[1], pnb)


def lexicon_nbest(
    log_probs: np.ndarray,
    lexicon: Lexicon,
    lm: NGramLM | None = None,
    *,
    beam: int = 32,
    blank_penalty: float = 0.0,
    lm_weight: float = 0.5,
    word_bonus: float = 0.0,
    prune: float = -12.0,
    top_k: int = 12,
) -> list[Hypothesis]:
    """Distinct finished word sequences of the lexicon search, best first.

    Each hypothesis keeps its acoustic (CTC prefix) and n-gram LM log scores apart, so an
    n-best rescorer can recombine them with other scores.
    """
    _check_log_probs(log_probs)
    if beam < 1:
        raise ValueError("beam must be positive")
    # key: (words, trie node, last label); value: [pb, pnb, lm score]
    State = tuple[tuple[str, ...], int, int | None]
    beams: dict[State, list[float]] = {((), 0, None): [0.0, NEG_INF, 0.0]}

    def lm_score(words: tuple[str, ...], word: str) -> float:
        return lm.log_prob(words, word) if lm is not None else 0.0

    def rank(item: tuple[State, list[float]]) -> float:
        (words, _, _), (pb, pnb, lm_total) = item
        return _logadd(pb, pnb) + lm_weight * lm_total + word_bonus * len(words)

    for frame in log_probs:
        blank = float(frame[BLANK_ID]) - blank_penalty
        tokens = _candidates(frame, prune, top_k)
        following: dict[State, list[float]] = {}
        add = functools.partial(_accumulate, following)

        for state, (pb, pnb, lm_total) in beams.items():
            words, node, last = state
            total = _logadd(pb, pnb)
            add(state, total + blank, NEG_INF, lm_total)
            if last is not None:
                add(state, NEG_INF, pnb + float(frame[last]), lm_total)
            for token in tokens:
                source = pb if token == last else total
                if source == NEG_INF:
                    continue
                score = source + float(frame[token])
                if token == WORD_BOUNDARY_ID:
                    for word in lexicon.nodes[node].words:
                        add(
                            ((*words, word), 0, token),
                            NEG_INF,
                            score,
                            lm_total + lm_score(words, word),
                        )
                else:
                    child = lexicon.nodes[node].children.get(token)
                    if child is not None:
                        add((words, child, token), NEG_INF, score, lm_total)
        beams = dict(sorted(following.items(), key=lambda kv: -rank(kv))[:beam])

    finished: dict[tuple[str, ...], tuple[float, float]] = {}
    for (words, node, _), (pb, pnb, lm_total) in beams.items():
        options = [(words, lm_total)] if node == 0 else []
        options += [((*words, w), lm_total + lm_score(words, w)) for w in lexicon.nodes[node].words]
        for candidate, candidate_lm in options:
            if not candidate:
                continue
            final_lm = candidate_lm + (lm.log_prob(candidate, EOS) if lm is not None else 0.0)
            acoustic = _logadd(pb, pnb)
            previous = finished.get(candidate)
            if previous is None or acoustic > previous[0]:
                finished[candidate] = (acoustic, final_lm)
    hypotheses = [
        Hypothesis(words, acoustic, final_lm) for words, (acoustic, final_lm) in finished.items()
    ]
    # Same order as the earlier max over (score, words): ties go to the larger tuple.
    hypotheses.sort(key=lambda h: (h.score(lm_weight, word_bonus), h.words), reverse=True)
    return hypotheses


@dataclass(frozen=True)
class Hypothesis:
    """One finished word sequence with its separable score components."""

    words: tuple[str, ...]
    acoustic: float
    lm: float

    def score(self, lm_weight: float, word_bonus: float) -> float:
        return self.acoustic + lm_weight * self.lm + word_bonus * len(self.words)


def lexicon_beam_search(
    log_probs: np.ndarray,
    lexicon: Lexicon,
    lm: NGramLM | None = None,
    *,
    beam: int = 32,
    blank_penalty: float = 0.0,
    lm_weight: float = 0.5,
    word_bonus: float = 0.0,
    prune: float = -12.0,
    top_k: int = 12,
) -> LexiconDecoding:
    """CTC prefix search whose phoneme prefixes must spell lexicon words.

    A word boundary token closes the current word, branching over homophones with the
    LM. Hypotheses must end on a boundary (references always do); a final open word is
    closed implicitly. Returns words and their frozen-rule phoneme sequence.
    """
    hypotheses = lexicon_nbest(
        log_probs, lexicon, lm, beam=beam, blank_penalty=blank_penalty, lm_weight=lm_weight,
        word_bonus=word_bonus, prune=prune, top_k=top_k,
    )  # fmt: skip
    if not hypotheses:
        return LexiconDecoding((), (), NEG_INF)
    best = hypotheses[0]
    return LexiconDecoding(
        best.words,
        tuple(words_to_phonemes(best.words, lexicon.pronunciations)),
        best.score(lm_weight, word_bonus),
    )


def filter_heldout(
    sentences: Iterable[str], heldout: Iterable[str]
) -> tuple[list[list[str]], dict[str, object]]:
    """Drop every LM/lexicon sentence whose normalized text equals a held-out sentence."""
    banned = {normalize_sentence(s) for s in heldout}
    kept, removed = [], 0
    digest = hashlib.sha256()
    for sentence in sentences:
        normalized = normalize_sentence(sentence)
        if not normalized:
            continue
        if normalized in banned:
            removed += 1
            continue
        kept.append(normalized.split())
        digest.update(normalized.encode() + b"\n")
    return kept, {
        "kept": len(kept),
        "removed_heldout_matches": removed,
        "heldout_sentences": len(banned),
        "filtered_text_sha256": digest.hexdigest(),
    }
