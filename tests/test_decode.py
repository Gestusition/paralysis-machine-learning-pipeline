import math

import cmudict
import numpy as np
import pytest

from paralysis_pipeline.data import PHONEMES, WORD_BOUNDARY_ID
from paralysis_pipeline.decode import (
    Lexicon,
    NGramLM,
    filter_heldout,
    lexicon_beam_search,
    lexicon_nbest,
    log_softmax,
    prefix_beam_search,
    word_pronunciation,
    words_to_phonemes,
)
from paralysis_pipeline.evaluate import greedy_decode

CLASS = {p: i for i, p in enumerate(PHONEMES)}
WORDS = ["how", "good", "are", "you", "hood", "tell", "my", "nurse", "hello", "to", "two"]


@pytest.fixture(scope="module")
def lexicon() -> Lexicon:
    return Lexicon.build(WORDS + ["notaword_zz"], cmudict.dict())


def emissions(labels, *, strength=5.0, blank=2.0, noise=0.5, seed=0, gap=2):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, noise, (gap * len(labels) + 3, 41))
    logits[:, 0] += blank
    for position, label in enumerate(labels):
        logits[1 + gap * position, label] += strength
    return log_softmax(logits)


def test_prefix_beam_matches_greedy_on_peaky_posteriors():
    labels = [CLASS["HH"], CLASS["AW"], WORD_BOUNDARY_ID]
    log_probs = emissions(labels, noise=0.0)
    assert prefix_beam_search(log_probs, beam=8) == labels
    import torch

    greedy = greedy_decode(torch.from_numpy(log_probs)[None], torch.tensor([len(log_probs)]))
    assert greedy[0] == labels


def test_prefix_beam_merges_paths_and_keeps_repeats():
    # Repeated label separated by blank frames survives; adjacent frames collapse.
    log_probs = np.full((5, 41), -20.0)
    log_probs[:, 0] = -0.01
    log_probs[0, 5], log_probs[0, 0] = -0.01, -20
    log_probs[2, 5], log_probs[2, 0] = -0.01, -20
    assert prefix_beam_search(log_probs) == [5, 5]
    log_probs[1, 5], log_probs[1, 0] = -0.01, -20
    assert prefix_beam_search(log_probs) == [5]


def test_blank_penalty_recovers_weak_emissions():
    labels = [CLASS["T"], CLASS["UW"], WORD_BOUNDARY_ID]
    log_probs = emissions(labels, strength=2.0, blank=2.5, noise=0.0)
    assert prefix_beam_search(log_probs) == []
    assert prefix_beam_search(log_probs, blank_penalty=1.0) == labels


def test_decoder_input_validation():
    with pytest.raises(ValueError, match="shape"):
        prefix_beam_search(np.zeros((3, 5)))
    with pytest.raises(ValueError, match="finite"):
        prefix_beam_search(np.full((3, 41), np.nan))
    with pytest.raises(ValueError, match="beam"):
        prefix_beam_search(np.zeros((3, 41)), beam=0)


def test_lexicon_build_uses_frozen_first_pronunciation(lexicon):
    assert "notaword_zz" not in lexicon.pronunciations
    assert lexicon.pronunciations["to"] == lexicon.pronunciations["two"]
    assert word_pronunciation("to", cmudict.dict()) == (CLASS["T"], CLASS["UW"])
    assert word_pronunciation("x", {"x": [["Q1"]]}) is None
    assert word_pronunciation("x", {"x": [[]]}) is None
    over = Lexicon.build(["pike's"], cmudict.dict(), {"pike's": ["P", "AY", "K", "S"]})
    assert over.pronunciations["pike's"] == tuple(CLASS[p] for p in ("P", "AY", "K", "S"))
    assert len(lexicon.digest()) == 64 and len(lexicon) == len(WORDS)
    with pytest.raises(ValueError):
        Lexicon({})
    with pytest.raises(ValueError):
        Lexicon({"bad": (WORD_BOUNDARY_ID,)})


def test_lexicon_search_corrects_a_substitution_with_the_lm(lexicon):
    lm = NGramLM(3).fit(
        [s.split() for s in ["how good are you", "tell my nurse hello", "how are you"]]
    )
    reference = words_to_phonemes(["how", "good", "are", "you"], lexicon.pronunciations)
    noisy = list(reference)
    noisy[3] = CLASS["UW"]  # "good" G UH D -> G UW D is not a word
    log_probs = emissions(noisy, strength=6.0)
    for position, label in enumerate(reference):
        log_probs[1 + 2 * position, label] = max(log_probs[1 + 2 * position, label], -3.0)
    assert prefix_beam_search(log_probs) == noisy
    result = lexicon_beam_search(log_probs, lexicon, lm, lm_weight=1.0)
    assert result.words == ("how", "good", "are", "you")
    assert list(result.phonemes) == reference
    assert math.isfinite(result.score)


def test_lexicon_search_homophones_open_word_and_no_lm(lexicon):
    lm = NGramLM(2).fit([["go", "to", "bed"], ["two", "dogs"]])
    labels = list(lexicon.pronunciations["two"])  # no closing boundary: closed implicitly
    result = lexicon_beam_search(emissions(labels, noise=0.0), lexicon, lm)
    assert result.words in {("to",), ("two",)}
    plain = lexicon_beam_search(emissions(labels + [WORD_BOUNDARY_ID], noise=0.0), lexicon)
    assert plain.words in {("to",), ("two",)}
    empty = lexicon_beam_search(emissions([CLASS["ZH"]], noise=0.0), lexicon, lm)
    assert empty.words == () and empty.score == float("-inf")
    with pytest.raises(ValueError):
        lexicon_beam_search(np.zeros((2, 41)), lexicon, beam=0)


def test_kneser_ney_is_normalized_and_prefers_seen_order():
    lm = NGramLM(3).fit([["a", "b", "c"], ["a", "c"], ["b", "c", "a"]])
    for history in ([], ["a"], ["a", "b"], ["q", "z"]):
        total = sum(math.exp(lm.log_prob(history, w)) for w in sorted(lm.vocabulary))
        assert total == pytest.approx(1.0, abs=1e-9)
    assert lm.sentence_log_prob(["a", "b", "c"]) > lm.sentence_log_prob(["c", "b", "a"])
    assert lm.log_prob([], "never") == lm.log_prob([], "<unk>")
    unigram = NGramLM(1).fit([["a"], ["b"]])
    assert unigram.log_prob(["a"], "b") == unigram.log_prob([], "b")
    with pytest.raises(RuntimeError):
        NGramLM().log_prob([], "a")
    with pytest.raises(ValueError):
        NGramLM().fit([])
    with pytest.raises(ValueError):
        NGramLM(order=0)


def test_heldout_filter_removes_normalized_matches():
    kept, report = filter_heldout(
        ["How good are you?", "tell my nurse", "", "HOW GOOD ARE YOU"], ["how good are you"]
    )
    assert kept == [["tell", "my", "nurse"]]
    assert report["removed_heldout_matches"] == 2 and report["kept"] == 1
    _, again = filter_heldout(["tell my nurse"], [])
    assert again["filtered_text_sha256"] == report["filtered_text_sha256"]


def test_pruned_capped_lm_stays_normalized_and_round_trips(tmp_path):
    text = [["a", "b", "c"], ["a", "c"], ["b", "c", "a"], ["a", "b", "rare"]]
    lm = NGramLM(3).fit(text, min_count=2, vocabulary=["a", "b", "c"])
    assert "rare" not in lm.vocabulary and "<unk>" in lm.vocabulary
    assert lm.n_grams[-1] < NGramLM(3).fit(text).n_grams[-1]
    for history in ([], ["a"], ["a", "b"]):
        total = sum(math.exp(lm.log_prob(history, w)) for w in sorted(lm.vocabulary))
        assert total == pytest.approx(1.0, abs=1e-9)
    path = tmp_path / "lm.json.gz"
    lm.save(path, {"source": "test"})
    restored, provenance = NGramLM.load(path)
    assert provenance == {"source": "test"} and restored.n_grams == lm.n_grams
    for history, word in ((["a"], "b"), (["a", "b"], "c"), ([], "rare")):
        assert restored.log_prob(history, word) == pytest.approx(lm.log_prob(history, word))
    with pytest.raises(ValueError, match="min_count"):
        NGramLM().fit(text, min_count=0)
    with pytest.raises(RuntimeError):
        NGramLM().save(path)
    import gzip
    import json

    with gzip.open(tmp_path / "bad.json.gz", "wt") as file:
        json.dump({"format": "other"}, file)
    with pytest.raises(ValueError, match="Kneser"):
        NGramLM.load(tmp_path / "bad.json.gz")


def _substitution_case(lexicon):
    lm = NGramLM(3).fit([["how", "good", "are", "you"], ["tell", "my", "nurse", "hello"]] * 3)
    reference = words_to_phonemes(["how", "good", "are", "you"], lexicon.pronunciations)
    noisy = words_to_phonemes(["how", "hood", "are", "you"], lexicon.pronunciations)
    log_probs = emissions(noisy, noise=0.3, seed=2)
    for position, label in enumerate(reference):
        log_probs[1 + 2 * position, label] = max(log_probs[1 + 2 * position, label], -3.0)
    return lm, reference, log_probs


def test_nbest_top_matches_beam_search_and_is_distinct(lexicon):
    lm, _, log_probs = _substitution_case(lexicon)
    hypotheses = lexicon_nbest(log_probs, lexicon, lm, lm_weight=1.0, word_bonus=0.5)
    best = lexicon_beam_search(log_probs, lexicon, lm, lm_weight=1.0, word_bonus=0.5)
    assert hypotheses[0].words == best.words
    assert hypotheses[0].score(1.0, 0.5) == pytest.approx(best.score)
    assert len({h.words for h in hypotheses}) == len(hypotheses) > 1
    scores = [h.score(1.0, 0.5) for h in hypotheses]
    assert scores == sorted(scores, reverse=True)


def test_llm_rescoring_can_flip_the_choice_and_tunes_on_validation(lexicon):
    from paralysis_pipeline.rescore import (
        add_llm_scores,
        build_nbest,
        score_rows,
        sentence_text,
        tune_rows,
    )

    lm, reference, log_probs = _substitution_case(lexicon)
    record = {"trial_id": "t", "session": "s", "reference": reference, "errors": 3}
    rows = build_nbest(
        [record], {"t": log_probs}, {"t": "how good are you"},
        {"blank_penalty": 0.0, "lm_weight": 0.0, "word_bonus": 0.0}, 8, lexicon=lexicon, lm=lm,
    )  # fmt: skip
    candidates = rows[0]["candidates"]
    assert 1 < len(candidates) <= 8
    assert any(c["words"] == ["how", "good", "are", "you"] for c in candidates)

    def oracle_llm(texts):
        return [0.0 if t == "How good are you." else -50.0 for t in texts]

    assert add_llm_scores(rows, oracle_llm, "sentence") == len(candidates)
    off = {"lm_weight": 0.0, "word_bonus": 0.0, "llm_weight": 0.0, "text_format": "sentence"}
    on = off | {"llm_weight": 1.0}
    with_llm, decoded = score_rows(rows, on)
    assert decoded[0]["words"] == ["how", "good", "are", "you"]
    assert with_llm["system_per"] == 0.0 == with_llm["oracle_per"]
    assert score_rows(rows, off)[0]["system_per"] >= with_llm["system_per"]
    grid = {"lm_weight": (0.0,), "word_bonus": (0.0,), "llm_weight": (0.0, 1.0)}
    settings, trials = tune_rows(rows, ["sentence"], grid, every=1)
    assert settings["llm_weight"] == 1.0 and len(trials) == 2
    assert sentence_text(["i", "am"], "plain") == "i am"
    with pytest.raises(ValueError):
        sentence_text(["a"], "other")


def test_llm_cache_skips_scored_sentences_and_torn_lines(tmp_path):
    from paralysis_pipeline.rescore import add_llm_scores

    rows = [{"candidates": [{"words": ["a"]}, {"words": ["b"]}]}]
    cache = tmp_path / "llm.jsonl"
    calls = []

    def scorer(texts):
        calls.append(list(texts))
        return [-float(len(t)) for t in texts]

    assert add_llm_scores(rows, scorer, "plain", cache=cache, chunk=1) == 2
    with cache.open("a", encoding="utf-8") as file:
        file.write('["c", -1')  # torn last line
    add_llm_scores(rows, scorer, "plain", cache=cache)
    assert calls == [["a"], ["b"]]
    assert rows[0]["candidates"][1]["llm_plain"] == -1.0
