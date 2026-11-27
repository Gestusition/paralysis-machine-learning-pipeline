"""Unit tests for n-best construction, cached LLM rescoring and grid tuning."""

from __future__ import annotations

import json

import cmudict
import pytest

from paralysis_pipeline.decode import words_to_phonemes
from paralysis_pipeline.decode_eval import build_language_model
from paralysis_pipeline.rescore import (
    add_llm_scores,
    build_nbest,
    choose,
    score_rows,
    sentence_text,
    tune_rows,
)
from tests.test_decode_eval import ASSIGN, SENTENCES, posterior


def test_sentence_text_formats_and_validates():
    assert sentence_text(["tell", "my", "nurse"], "plain") == "tell my nurse"
    assert sentence_text(["tell", "my", "nurse"], "sentence") == "Tell my nurse."
    with pytest.raises(ValueError, match="text format"):
        sentence_text(["hi"], "invalid")


def test_nbest_cached_scoring_and_tuning(tmp_path):
    lexicon, lm, _ = build_language_model(
        SENTENCES, ASSIGN, lexicon_source=cmudict.dict(), order=2
    )
    reference = words_to_phonemes("tell my nurse".split(), lexicon.pronunciations)
    records = [
        {"trial_id": "v2", "session": "s", "track": "A1", "reference": reference, "errors": 1}
    ]
    posteriors = {"v2": posterior(reference, corrupt=(1,))}
    settings = {"blank_penalty": 0.0, "lm_weight": 0.6, "word_bonus": 0.0}

    rows = build_nbest(records, posteriors, SENTENCES, settings, n=4, lexicon=lexicon, lm=lm)
    assert len(rows) == 1 and len(rows[0]["candidates"]) >= 1
    with pytest.raises(ValueError, match="positive"):
        build_nbest(records, posteriors, SENTENCES, settings, n=0, lexicon=lexicon, lm=lm)

    cache = tmp_path / "llm-cache.jsonl"
    # Pre-populate cache with one valid line and one truncated (power-loss) line.
    cache.write_text(json.dumps(["cached only", -1.0]) + "\n{\"broken", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_scorer(texts):
        calls.append(list(texts))
        return [0.0 if t == "tell my nurse" else -10.0 for t in texts]

    n_distinct = add_llm_scores(rows, fake_scorer, "plain", cache=cache, chunk=2)
    assert n_distinct == len({sentence_text(c["words"], "plain") for c in rows[0]["candidates"]})
    assert all("llm_plain" in c for c in rows[0]["candidates"])

    # Second pass hits the cache completely without invoking the scorer again.
    calls.clear()
    add_llm_scores(rows, fake_scorer, "plain", cache=cache)
    assert calls == []

    chosen = choose(
        rows[0]["candidates"],
        {"text_format": "plain", "lm_weight": 0.6, "word_bonus": 0.0, "llm_weight": 1.0},
    )
    assert chosen is not None and chosen["words"] == ["tell", "my", "nurse"]

    best_settings, trials = tune_rows(
        rows,
        formats=("plain",),
        grid={"lm_weight": (0.6,), "word_bonus": (0.0,), "llm_weight": (0.0, 1.0)},
        every=1,
    )
    assert len(trials) == 2
    metrics, decoded = score_rows(rows, best_settings)
    assert metrics["system_per"] == 0.0
    assert metrics["oracle_per"] == 0.0
    assert decoded[0]["words"] == ["tell", "my", "nurse"]
