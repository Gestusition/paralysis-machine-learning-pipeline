from __future__ import annotations

import json

import pytest

from paralysis_pipeline import intervals


def _record(tid: str, session: str, errors: int, tokens: int, word_errors: int = 0) -> dict:
    return {
        "trial_id": tid,
        "session": session,
        "reference": [1] * tokens,
        "reference_words": ["w"] * 4,
        "system_errors": errors,
        "word_errors": word_errors,
    }


@pytest.fixture
def records() -> list[dict]:
    rows = []
    for day, rate in enumerate((0, 1, 2, 3)):
        for t in range(5):
            rows.append(_record(f"s{day}_t{t}", f"t15.2024.01.0{day + 1}", rate, 10, t % 2))
    return rows


def test_estimate_is_corpus_rate_and_interval_contains_it(records) -> None:
    for cluster in intervals.CLUSTERS:
        result = intervals.bootstrap_interval(records, cluster=cluster, resamples=500)
        assert result["estimate"] == pytest.approx(30 / 200)
        lower, upper = result["ci"]
        assert 0 <= lower <= result["estimate"] <= upper <= 0.3
        assert result["n_units"] == (4 if cluster == "session" else 20)
    words = intervals.bootstrap_interval(records, "wer", "trial", resamples=200)
    assert words["estimate"] == pytest.approx(8 / 80)


def test_session_interval_is_wider_than_trial_interval_for_clustered_errors(records) -> None:
    session = intervals.bootstrap_interval(records, cluster="session", resamples=2000)
    trial = intervals.bootstrap_interval(records, cluster="trial", resamples=2000)
    assert session["ci"][1] - session["ci"][0] > trial["ci"][1] - trial["ci"][0]


def test_intervals_are_reproducible_for_a_seed(records) -> None:
    first = intervals.bootstrap_interval(records, resamples=300, seed=7)
    assert first == intervals.bootstrap_interval(records, resamples=300, seed=7)
    assert intervals.bootstrap_interval(records, cluster="session", resamples=1)["resamples"] == 1


def test_constant_rates_give_a_degenerate_interval() -> None:
    rows = [_record(f"t{i}", f"t15.2024.01.0{i % 2 + 1}", 2, 10) for i in range(6)]
    result = intervals.bootstrap_interval(rows, cluster="trial", resamples=100)
    assert result["ci"] == [pytest.approx(0.2), pytest.approx(0.2)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"metric": "cer"}, "metric"),
        ({"cluster": "block"}, "cluster"),
        ({"resamples": 0}, "resamples"),
        ({"level": 1.0}, "level"),
    ],
)
def test_invalid_arguments_are_rejected(records, kwargs, message) -> None:
    with pytest.raises(ValueError, match=message):
        intervals.bootstrap_interval(records, **kwargs)


def test_invalid_counts_and_single_session_are_rejected(records) -> None:
    bad = [dict(records[0], reference=[])] + records[1:]
    with pytest.raises(ValueError, match="invalid system_per"):
        intervals.bootstrap_interval(bad)
    one_day = [r for r in records if r["session"] == records[0]["session"]]
    with pytest.raises(ValueError, match="at least two sessions"):
        intervals.bootstrap_interval(one_day, cluster="session")


def test_load_records_rejects_empty_and_duplicate_files(tmp_path, records) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n")
    with pytest.raises(ValueError, match="unique"):
        intervals.load_records(empty)
    duplicate = tmp_path / "dup.jsonl"
    duplicate.write_text("\n".join(json.dumps(records[0]) for _ in range(2)))
    with pytest.raises(ValueError, match="unique"):
        intervals.load_records(duplicate)


def test_cli_prints_and_writes_all_intervals(tmp_path, records, capsys) -> None:
    decoded = tmp_path / "decoded.jsonl"
    decoded.write_text("".join(json.dumps(r) + "\n" for r in records))
    out = tmp_path / "intervals.json"
    intervals.main([str(decoded), "--resamples", "50", "--out", str(out)])
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads(out.read_text())
    assert printed["n_trials"] == 20 and printed["n_sessions"] == 4
    kinds = {(i["metric"], i["cluster"]) for i in printed["intervals"]}
    assert kinds == {(m, c) for m in intervals.DECODED_METRICS for c in intervals.CLUSTERS}


def test_greedy_per_metric_reads_prediction_error_counts(records) -> None:
    greedy = [dict(r, errors=r["system_errors"] + 1) for r in records]
    result = intervals.bootstrap_interval(greedy, "per", "session", resamples=200)
    assert result["estimate"] == pytest.approx(50 / 200)
    summary = intervals.summarize_intervals(greedy, metrics=["per"], resamples=20)
    assert [i["metric"] for i in summary["intervals"]] == ["per", "per"]
