import json

import cmudict
import numpy as np
import pytest

from paralysis_pipeline.decode import NGramLM, log_softmax, words_to_phonemes
from paralysis_pipeline.decode_eval import score
from paralysis_pipeline.lm_text import (
    build,
    clean_sentences,
    filtered_stream,
    load_model,
    write_sentences,
)

LEXICON = cmudict.dict()
SENTENCES = {
    "t1": "how good are you",
    "t2": "tell my nurse hello",
    "v1": "how are you doing today",
    "x1": "tell my nurse",
}
ASSIGN = {"t1": "train", "t2": "train", "v1": "val", "x1": "test"}


def known(word):
    return word in LEXICON


def test_clean_sentences_normalizes_and_filters():
    text = "How are you? I have 2 dogs. Zxqv blorp wug. Fine thanks a lot!\nok"
    assert list(clean_sentences(text, known)) == ["how are you", "fine thanks a lot"]


def test_write_sentences_limits_and_hashes(tmp_path):
    documents = ["How are you? Tell my nurse hello.", "Good morning to you."]
    out = tmp_path / "lm" / "text.txt"
    report = write_sentences(documents, out, 2, known, log=lambda _: None)
    assert out.read_text().splitlines() == ["how are you", "tell my nurse hello"]
    assert report["sentences"] == 2 and report["documents"] == 1 and len(report["sha256"]) == 64
    with pytest.raises(FileExistsError):
        write_sentences(documents, out, 2, known)
    with pytest.raises(ValueError):
        write_sentences(documents, tmp_path / "other.txt", 0, known)


def test_filtered_stream_removes_heldout_sentences(tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("How are you doing today?\nsee you soon\nTELL MY NURSE\n\n")
    report = {}
    kept = list(filtered_stream(SENTENCES, ASSIGN, [extra], report))
    assert kept == [
        ["how", "good", "are", "you"],
        ["tell", "my", "nurse", "hello"],
        ["see", "you", "soon"],
    ]
    assert report["removed_heldout_matches"] == 2 and report["heldout_sentences"] == 2


def test_build_and_load_round_trip(tmp_path):
    extra = tmp_path / "extra.txt"
    extra.write_text("see you soon\nsee you soon\nhow are you\nzzqx you soon\n")
    out = tmp_path / "lm.json.gz"
    provenance = build(
        SENTENCES, ASSIGN, [extra], out, vocabulary_size=3, min_count=1, lexicon_source=LEXICON
    )
    assert provenance["kept"] == 6 and provenance["removed_heldout_matches"] == 0
    assert provenance["extra_text"][0]["file"] == "extra.txt"
    with pytest.raises(FileExistsError):
        build(SENTENCES, ASSIGN, [extra], out, lexicon_source=LEXICON)
    lexicon, lm, loaded = load_model(out, LEXICON)
    assert loaded["lexicon_sha256"] == lexicon.digest() and loaded["lm_file"] == "lm.json.gz"
    # Every training word is kept even beyond the capped frequency list.
    assert {"how", "good", "tell", "nurse", "hello"} <= set(lexicon.pronunciations)
    assert "zzqx" not in lm.vocabulary
    reference = words_to_phonemes(["how", "good", "are", "you"], lexicon.pronunciations)
    logits = np.zeros((2 * len(reference) + 3, 41))
    logits[:, 0] = 2
    for i, label in enumerate(reference):
        logits[1 + 2 * i, label] = 8
    records = [{"trial_id": "t1", "session": "s", "reference": reference, "errors": 0}]
    settings = {"blank_penalty": 0.0, "lm_weight": 0.5, "word_bonus": 0.0}
    posteriors = {"t1": log_softmax(logits)}
    single, _ = score(records, posteriors, SENTENCES, lexicon, lm, settings)
    parallel, _ = score(
        records, posteriors, SENTENCES, lexicon, lm, settings, workers=2, lm_file=out
    )
    assert single["system_per"] == parallel["system_per"] == 0


def test_load_model_rejects_a_changed_lexicon(tmp_path):
    lm = NGramLM(2).fit([["how", "are", "you"]])
    path = tmp_path / "lm.json.gz"
    lm.save(path, {"lexicon_sha256": "0" * 64})
    with pytest.raises(ValueError, match="lexicon"):
        load_model(path, LEXICON)
    lm.save(tmp_path / "plain.json.gz", json.loads("{}"))
    lexicon, _, _ = load_model(tmp_path / "plain.json.gz", LEXICON)
    assert set(lexicon.pronunciations) == {"how", "are", "you"}
