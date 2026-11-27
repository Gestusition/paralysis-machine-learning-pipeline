import json

import cmudict
import numpy as np
import pytest

from paralysis_pipeline.data import PHONEMES
from paralysis_pipeline.decode import Lexicon, log_softmax, words_to_phonemes
from paralysis_pipeline.decode_eval import build_language_model, load_runs, score, tune

CLASS = {p: i for i, p in enumerate(PHONEMES)}
SENTENCES = {
    "t1": "how good are you",
    "t2": "tell my nurse hello",
    "t3": "how are you",
    "v1": "how good are you doing",
    "v2": "tell my nurse",
}
ASSIGN = {"t1": "train", "t2": "train", "t3": "train", "v1": "val", "v2": "val"}


def posterior(labels, seed=0, corrupt=()):
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 0.3, (2 * len(labels) + 3, 41))
    logits[:, 0] += 2
    for i, label in enumerate(labels):
        logits[1 + 2 * i, CLASS["ZH"] if i in corrupt else label] += 6
        logits[1 + 2 * i, label] += 3
    return log_softmax(logits)


def write_run(directory, posteriors, references, track="A1"):
    directory.mkdir()
    with (directory / "predictions.jsonl").open("w") as file:
        for tid, reference in references.items():
            file.write(
                json.dumps(
                    {
                        "trial_id": tid,
                        "session": "s",
                        "track": track,
                        "reference": reference,
                        "errors": 1,
                    }  # fmt: skip
                )
                + "\n"
            )
    np.savez(directory / "log_probs.npz", **posteriors)


@pytest.fixture
def model():
    lexicon, lm, report = build_language_model(
        SENTENCES, ASSIGN, lexicon_source=cmudict.dict(), order=2
    )
    return lexicon, lm, report


def test_language_model_is_leak_filtered(model, tmp_path):
    lexicon, lm, report = model
    assert report["kept"] == 3 and report["removed_heldout_matches"] == 0
    assert "doing" not in lexicon.pronunciations  # val-only word never enters the lexicon
    extra = tmp_path / "extra.txt"
    extra.write_text("Tell my nurse.\nhow are you doing today\n")
    _, _, filtered = build_language_model(SENTENCES, ASSIGN, [extra], lexicon_source=cmudict.dict())
    assert filtered["removed_heldout_matches"] == 1
    assert filtered["extra_text"][0]["sha256"]
    assert filtered["filtered_text_sha256"] != report["filtered_text_sha256"]


def test_score_and_tune_prefer_lexicon_corrections(model):
    lexicon, lm, _ = model
    reference = words_to_phonemes("tell my nurse".split(), lexicon.pronunciations)
    records = [{"trial_id": "v2", "session": "s", "reference": reference, "errors": 2}]
    posteriors = {"v2": posterior(reference, corrupt=(1,))}
    settings = {"blank_penalty": 0.0, "lm_weight": 0.6, "word_bonus": 0.0}
    metrics, rows = score(records, posteriors, SENTENCES, lexicon, lm, settings)
    assert metrics["system_per"] == 0 and metrics["wer"] == 0
    assert metrics["beam_per"] > 0
    assert metrics["neural_per"] == 2 / len(reference)
    assert rows[0]["words"] == ["tell", "my", "nurse"]
    grid = {"blank_penalty": (0.0, 0.5), "lm_weight": (0.6,), "word_bonus": (0.0,)}
    best, trials = tune(
        records, posteriors, SENTENCES, lexicon, lm, grid=grid, every=1, log=lambda _: None
    )
    assert len(trials) == 2 and best == trials[0]["settings"]
    parallel, _ = score(records, posteriors, SENTENCES, lexicon, lm, settings, workers=2)
    assert parallel["system_per"] == metrics["system_per"]
    with pytest.raises(ValueError):
        score([], posteriors, SENTENCES, lexicon, lm, settings)


def test_load_runs_averages_and_validates(tmp_path):
    reference = [CLASS["T"], CLASS["UW"], CLASS["|"]]
    first, second = posterior(reference, 1), posterior(reference, 2)
    write_run(tmp_path / "a", {"v2": first}, {"v2": reference})
    write_run(tmp_path / "b", {"v2": second}, {"v2": reference})
    records, averaged = load_runs([tmp_path / "a", tmp_path / "b"])
    assert records[0]["trial_id"] == "v2"
    assert records[0]["errors"] == 0
    np.testing.assert_allclose(np.exp(averaged["v2"]).sum(-1), 1, rtol=1e-6)
    np.testing.assert_allclose(averaged["v2"], log_softmax((first + second) / 2), rtol=1e-6)
    write_run(tmp_path / "c", {"v2": first[:-1]}, {"v2": reference})
    with pytest.raises(ValueError, match="frame"):
        load_runs([tmp_path / "a", tmp_path / "c"])
    write_run(tmp_path / "d", {"v2": first}, {"v2": reference[:2]})
    with pytest.raises(ValueError, match="identical"):
        load_runs([tmp_path / "a", tmp_path / "d"])
    write_run(tmp_path / "e", {"v2": first}, {"v2": reference}, track="A0")
    with pytest.raises(ValueError, match="track"):
        load_runs([tmp_path / "a", tmp_path / "e"])
    write_run(tmp_path / "f", {"other": first}, {"v2": reference})
    with pytest.raises(ValueError, match="match"):
        load_runs([tmp_path / "f"])
    with pytest.raises(ValueError):
        load_runs([])


def test_lexicon_type_is_shared(model):
    assert isinstance(model[0], Lexicon)
