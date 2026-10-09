from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from paralysis_pipeline import supplementary


class _Payload:
    def __reduce__(self):
        return (os.system, ("echo unsafe",))


def test_safe_load_pickle_accepts_containers_and_arrays(tmp_path: Path) -> None:
    path = tmp_path / "ok.pkl"
    content = {"days": [1, 2], "ratings": np.arange(3), "nested": ({"a": 1.5},)}
    path.write_bytes(pickle.dumps(content))
    loaded = supplementary.safe_load_pickle(path)
    assert loaded["days"] == [1, 2]
    np.testing.assert_array_equal(loaded["ratings"], np.arange(3))
    assert loaded["nested"] == ({"a": 1.5},)


def test_safe_load_pickle_refuses_arbitrary_callables(tmp_path: Path) -> None:
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(_Payload()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        supplementary.safe_load_pickle(path)


def test_parse_baseline_log_picks_earliest_best_step(baseline_dir: Path) -> None:
    batch, per, rows = supplementary.parse_baseline_log(baseline_dir / "training_log")
    assert (batch, per) == (4000, 0.1)
    assert rows == [
        {"session": "t15.2023.08.13", "log_split": "val", "per": 0.09},
        {"session": "t15.2023.08.13", "log_split": "test", "per": 0.11},
    ]


def test_parse_baseline_log_requires_validation_steps(tmp_path: Path) -> None:
    path = tmp_path / "log"
    path.write_text("t15.2023.08.13 val PER: 0.5\n")
    with pytest.raises(ValueError, match="no validation"):
        supplementary.parse_baseline_log(path)


def _personal_use() -> dict:
    return {
        "total_use_time": {25: 0, 27: 7200.0},
        "total_trial_count": {27: 2},
        "trialized_info": {
            "post_implant_day": [27, 27],
            "trial_duration": [np.float64(10.5), 4.0],
            "num_words": [4, 0],
            "wpm": [np.float64(22.86), float("nan")],
            "correctness_rating": ["correct", "blank trial"],
        },
    }


def _copy_task() -> dict:
    return {
        "post_implant_day": [25, 25, 30],
        "vocab_size": [50, 50, 125000],
        "speech_duration_s": [np.float64(4.1), 3.0, 5.0],
        "cue_sentence": ["Clean that up.", "you feel bad", "hello there"],
        "decoded_sentence": ["clean that up", "you feel", "yellow there"],
        "cue_sentence_phonemes": [["K", "SIL", "AH"], ["Y", "UW"], ["HH", "EH", "SIL"]],
        "decoded_phonemes_raw": [["K", "AH"], ["Y"], ["Y", "EH"]],
        "decoded_logits": [np.zeros((2, 41))] * 3,
    }


def test_edit_distance() -> None:
    assert supplementary.edit_distance("kitten", "sitting") == 3
    assert supplementary.edit_distance([], ["a"]) == 1
    assert supplementary.edit_distance(["a", "b"], ["a", "b"]) == 0


def test_personal_use_tables() -> None:
    days, sentences = supplementary.personal_use_tables(_personal_use())
    assert days == [
        {"post_implant_day": 25, "use_hours": 0.0, "n_sentences": 0},
        {"post_implant_day": 27, "use_hours": 2.0, "n_sentences": 2},
    ]
    assert sentences[0] == {
        "post_implant_day": 27,
        "duration_s": 10.5,
        "n_words": 4,
        "wpm": 22.86,
        "correctness_rating": "correct",
    }
    assert sentences[1]["wpm"] == ""
    with pytest.raises(ValueError, match="personal use"):
        supplementary.personal_use_tables({"total_use_time": {}})


def test_copy_task_rows_and_daily_rates() -> None:
    rows = supplementary.copy_task_rows(_copy_task())
    assert [(r["word_errors"], r["n_words"]) for r in rows] == [(0, 3), (1, 3), (1, 2)]
    assert [(r["phoneme_errors"], r["n_phonemes"]) for r in rows] == [(0, 2), (1, 2), (1, 2)]
    assert "decoded_logits" not in rows[0]
    days = supplementary.copy_task_days(rows)
    assert days == [
        {"post_implant_day": 25, "vocab_size": 50, "n_sentences": 2, "wer": 0.1667, "per": 0.25},
        {"post_implant_day": 30, "vocab_size": 125000, "n_sentences": 1, "wer": 0.5, "per": 0.5},
    ]
    with pytest.raises(ValueError, match="copy task"):
        supplementary.copy_task_rows([])


def test_export_cli_writes_csv_tables(tmp_path: Path, capsys) -> None:
    source = tmp_path / "dryad"
    source.mkdir()
    (source / supplementary.PERSONAL_USE_FILE).write_bytes(pickle.dumps(_personal_use()))
    (source / supplementary.COPY_TASK_FILE).write_bytes(pickle.dumps(_copy_task()))
    out = tmp_path / "out"
    assert supplementary.main(["--source", str(source), "--out", str(out)]) == 0
    assert "'copy_task_online.csv': 3" in capsys.readouterr().out
    assert sorted(p.name for p in out.iterdir()) == [
        "copy_task_online.csv",
        "copy_task_online_days.csv",
        "personal_use_days.csv",
        "personal_use_sentences.csv",
    ]
    header = (out / "copy_task_online.csv").read_text().splitlines()[0]
    assert header.startswith("post_implant_day,vocab_size,speech_duration_s,n_words")


def test_pinned_sources_are_verified_before_loading_or_output(tmp_path, monkeypatch):
    import hashlib
    import json

    source = tmp_path / "source"
    source.mkdir()
    for name, value in (
        (supplementary.PERSONAL_USE_FILE, _personal_use()),
        (supplementary.COPY_TASK_FILE, _copy_task()),
    ):
        (source / name).write_bytes(pickle.dumps(value))
    entries = [
        {
            "name": p.name,
            "size": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in source.iterdir()
    ]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"files": entries}))
    assert (
        supplementary.main(
            ["--source", str(source), "--out", str(tmp_path / "valid"), "--manifest", str(manifest)]
        )
        == 0
    )
    loaded = []
    monkeypatch.setattr(supplementary, "safe_load_pickle", lambda p: loaded.append(p))
    for change, message in (("size", "size"), ("sha256", "SHA-256")):
        invalid = [dict(e) for e in entries]
        invalid[0][change] = 0 if change == "size" else "0" * 64
        manifest.write_text(json.dumps({"files": invalid}))
        with pytest.raises(ValueError, match=message):
            supplementary.export(source, tmp_path / "invalid", manifest=manifest)
        assert not loaded and not (tmp_path / "invalid").exists()
    manifest.write_text(json.dumps({"files": entries[:1]}))
    with pytest.raises(ValueError, match="both source files"):
        supplementary.verify_sources(source, manifest)
