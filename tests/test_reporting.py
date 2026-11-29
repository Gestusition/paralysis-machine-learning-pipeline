from __future__ import annotations

import builtins
import csv
import json
from pathlib import Path

import pytest

from paralysis_pipeline import reporting
from paralysis_pipeline.pipeline import ids_digest

DAYS = {"t15.2024.01.12": ("2024-01-12", 179), "t15.2024.01.14": ("2024-01-14", 181)}
TINY = {"architecture": "gru", "hidden": 8, "layers": 1}


def _write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def _jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def inputs(tmp_path: Path) -> dict:
    """Two test days x three trials, one train day, and every input file the report reads."""
    test_ids = [f"{s}_b00_t{i:03d}" for s in DAYS for i in range(3)]
    session = {tid: tid.split("_")[0] for tid in test_ids}
    splits = _write_csv(
        tmp_path / "splits.csv",
        [{"trial_id": "t15.2023.08.11_b00_t000", "split_standard": "train"}]
        + [{"trial_id": t, "split_standard": "test"} for t in test_ids],
    )
    metadata = _write_csv(
        tmp_path / "trials.csv",
        [
            {
                "trial_id": t,
                "session": session[t],
                "date": DAYS[session[t]][0],
                "post_implant_day": DAYS[session[t]][1],
            }
            for t in test_ids
        ],
    )
    decoded_rows = [
        {
            "trial_id": t,
            "session": session[t],
            "reference": [1] * 10,
            "reference_words": ["w"] * 4,
            "system_errors": i % 3,
            "word_errors": i % 2,
        }
        for i, t in enumerate(test_ids)
    ]
    decoded = _jsonl(tmp_path / "decode-A1/decoded.jsonl", decoded_rows)
    (decoded.parent / "metrics.json").write_text(
        json.dumps({"system_per": 6 / 60, "wer": 3 / 24, "neural_per": 12 / 60})
    )
    greedy_rows = [
        {"trial_id": t, "session": session[t], "reference": [1] * 10, "errors": 2} for t in test_ids
    ]
    greedy = _jsonl(tmp_path / "greedy/predictions.jsonl", greedy_rows)
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"parameters": 1234}))
    results, groups = {}, {}
    for offset, family in enumerate(reporting.BASELINE_FAMILIES.values()):
        runs = [f"{family}-s{seed}" for seed in range(3)]
        pers = [0.40 + offset / 100 + seed / 100 for seed in range(3)]
        groups[family] = {"runs": runs, "mean_per": sum(pers) / 3}
        for run, per in zip(runs, pers, strict=True):
            results[run] = {"per": per, "n_reference": 60, "n_trials": 6, "model_config": TINY}
    ledger = tmp_path / "audit.json"
    comparison = {"test_ids_sha256": ids_digest(test_ids), "test_ids_count": 6}
    ledger.write_text(
        json.dumps(
            {
                "final_comparisons": {"all": comparison | {"results": results}},
                "seed_summaries": groups,
            }
        )
    )
    return {
        "decoded": decoded,
        "greedy": greedy,
        "hybrid_summary": summary,
        "ledger": ledger,
        "metadata": metadata,
        "splits": splits,
        "predictions": {},
        "resamples": 200,
        "_ids": test_ids,
        "_greedy_rows": greedy_rows,
        "_decoded_rows": decoded_rows,
    }


def _build(inputs: dict, **changes) -> dict:
    kwargs = {k: v for k, v in inputs.items() if not k.startswith("_")} | changes
    return reporting.build_report(**kwargs)


def _cli_args(inputs: dict, out: Path) -> list[str]:
    args = ["--out", str(out), "--resamples", "100"]
    for key in ("decoded", "greedy", "hybrid_summary", "ledger", "metadata", "splits"):
        args += [f"--{key.replace('_', '-')}", str(inputs[key])]
    return args


def test_report_recomputes_hybrid_and_baseline_rows(inputs) -> None:
    report = _build(inputs)
    rows = {r.name: r for r in report["models"]}
    hybrid = rows[reporting.HYBRID_D2]
    assert hybrid.per == pytest.approx(0.1) and hybrid.success == pytest.approx(0.9)
    assert hybrid.wer == pytest.approx(3 / 24) and hybrid.parameters == 1234
    assert hybrid.ci_session[0] <= hybrid.per <= hybrid.ci_session[1]
    assert rows[reporting.HYBRID_D0].per == pytest.approx(0.2)
    gru = rows["GRU (width 96)"]
    assert gru.per == pytest.approx(0.41) and gru.per_sd == pytest.approx(0.01)
    assert gru.seeds == 3 and gru.ci_session is None
    # GRU width 8, one layer, two sessions' worth of adapters: counted from the config.
    assert gru.parameters > 0
    assert [r.name for r in report["models"]][:2] == [reporting.HYBRID_D2, reporting.HYBRID_D0]
    first_day = report["per_day"][0]
    assert first_day["date"] == "2024-01-12" and first_day["post_implant_day"] == 179
    assert first_day[reporting.HYBRID_D2] == pytest.approx(3 / 30)
    assert report["test_ids_sha256"] == ids_digest(inputs["_ids"])


def test_cli_writes_tables_json_and_charts(inputs, tmp_path, capsys) -> None:
    out = tmp_path / "report"
    assert reporting.main(_cli_args(inputs, out)) == 0
    names = {p.name for p in out.iterdir()}
    assert {"comparison.md", "comparison.csv", "per_day.csv", "report.json"} <= names
    assert {"per_by_model.png", "per_by_model.svg", "per_by_day.png", "per_by_day.svg"} <= names
    table = (out / "comparison.md").read_text(encoding="utf-8")
    assert "| Tomris-Hybrid (A1, D2 LM) |" in table and "| 2024-01-14 | 181 |" in table
    payload = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert payload["models"][0]["success"] == pytest.approx(0.9)
    with (out / "comparison.csv").open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == 6
    assert "wrote comparison.md" in capsys.readouterr().out


def test_mismatched_test_ids_fail_before_any_output(inputs, tmp_path, capsys) -> None:
    rows = inputs["_decoded_rows"]
    _jsonl(inputs["decoded"], rows[:-1])
    with pytest.raises(reporting.ReportError, match="1 missing, 0 extra"):
        _build(inputs)
    _jsonl(inputs["decoded"], rows + [rows[0]])
    with pytest.raises(reporting.ReportError, match="1 duplicated"):
        _build(inputs)
    out = tmp_path / "report"
    assert reporting.main(_cli_args(inputs, out)) == 1
    assert "differ from the frozen split" in capsys.readouterr().out
    assert not out.exists()


def test_ledgers_with_other_test_ids_or_incomplete_seeds_are_rejected(inputs) -> None:
    record = json.loads(inputs["ledger"].read_text())
    record["final_comparisons"]["all"]["test_ids_sha256"] = "0" * 64
    inputs["ledger"].write_text(json.dumps(record))
    with pytest.raises(reporting.ReportError, match="different test trial IDs"):
        _build(inputs)
    record["final_comparisons"]["all"]["test_ids_sha256"] = ids_digest(inputs["_ids"])
    del record["final_comparisons"]["all"]["results"]["gru-s2"]
    inputs["ledger"].write_text(json.dumps(record))
    with pytest.raises(reporting.ReportError, match="'gru' is missing runs"):
        _build(inputs)
    inputs["ledger"].write_text(json.dumps({"results": {}}))
    with pytest.raises(reporting.ReportError, match="final_comparisons"):
        _build(inputs)


def test_ledger_tokens_and_reported_means_must_agree(inputs) -> None:
    record = json.loads(inputs["ledger"].read_text())
    record["final_comparisons"]["all"]["results"]["gru-s1"]["n_reference"] = 59
    inputs["ledger"].write_text(json.dumps(record))
    with pytest.raises(reporting.ReportError, match="different reference tokens"):
        _build(inputs)
    record["final_comparisons"]["all"]["results"]["gru-s1"]["n_reference"] = 60
    record["seed_summaries"]["gru"]["mean_per"] = 0.5
    inputs["ledger"].write_text(json.dumps(record))
    with pytest.raises(reporting.ReportError, match="GRU \\(width 96\\) mean PER"):
        _build(inputs)


def test_recomputed_metrics_must_match_released_metrics(inputs) -> None:
    metrics = inputs["decoded"].parent / "metrics.json"
    metrics.write_text(json.dumps({"system_per": 0.11, "wer": 3 / 24}))
    with pytest.raises(reporting.ReportError, match="D2 LM\\) PER"):
        _build(inputs)
    metrics.write_text(json.dumps({"system_per": 0.1, "wer": 0.5}))
    with pytest.raises(reporting.ReportError, match="WER"):
        _build(inputs)
    metrics.write_text(json.dumps({"system_per": 0.1, "wer": 3 / 24, "neural_per": 0.3}))
    with pytest.raises(reporting.ReportError, match="D0 greedy\\) PER"):
        _build(inputs)
    (inputs["greedy"].parent / "metrics.json").write_text(json.dumps({"per": 0.2}))
    assert _build(inputs)["models"][1].per == pytest.approx(0.2)


def test_trials_must_join_trial_metadata(inputs) -> None:
    rows = list(csv.DictReader(inputs["metadata"].read_text(encoding="utf-8").splitlines()))
    _write_csv(inputs["metadata"], rows[1:])
    with pytest.raises(reporting.ReportError, match="no matching row"):
        _build(inputs)


def test_split_without_test_trials_is_rejected(inputs) -> None:
    _write_csv(
        inputs["splits"], [{"trial_id": "t15.2023.08.11_b00_t000", "split_standard": "train"}]
    )
    with pytest.raises(reporting.ReportError, match="no test trials"):
        _build(inputs)


def test_baseline_predictions_add_per_day_rows_and_intervals(inputs, tmp_path) -> None:
    path = _jsonl(tmp_path / "gru96.jsonl", [dict(r, errors=5) for r in inputs["_greedy_rows"]])
    report = _build(inputs, predictions={"GRU (width 96)": path})
    rows = {r.name: r for r in report["models"]}
    assert rows["GRU (width 96)"].seeds == 3 and rows["GRU (width 96)"].ci_session is None
    seed0 = rows["GRU (width 96) (seed 0)"]
    assert seed0.seeds == 1 and seed0.per == pytest.approx(0.5)
    assert seed0.ci_session == [pytest.approx(0.5), pytest.approx(0.5)]
    assert seed0.parameters == rows["GRU (width 96)"].parameters
    assert report["per_day"][1]["GRU (width 96) (seed 0)"] == pytest.approx(0.5)
    with pytest.raises(reporting.ReportError, match="unknown baseline labels"):
        _build(inputs, predictions={"LSTM": path})
    with pytest.raises(reporting.ReportError, match="cannot read"):
        _build(inputs, predictions={"GRU (width 96)": tmp_path / "missing.jsonl"})


def test_cli_parses_labelled_predictions(inputs, tmp_path, capsys) -> None:
    path = _jsonl(tmp_path / "gru96.jsonl", inputs["_greedy_rows"])
    out = tmp_path / "report"
    args = _cli_args(inputs, out) + ["--predictions", f"GRU (width 96)={path}", "--no-charts"]
    assert reporting.main(args) == 0
    assert not (out / "per_by_model.png").exists()
    assert "GRU (width 96)" in (out / "per_day.csv").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        reporting.main([*_cli_args(inputs, out), "--predictions", "no-separator"])
    assert "LABEL=PATH" in capsys.readouterr().err


def test_charts_are_skipped_with_a_hint_without_matplotlib(inputs, tmp_path, monkeypatch, capsys):
    real_import = builtins.__import__

    def without_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_matplotlib)
    out = tmp_path / "report"
    assert reporting.main(_cli_args(inputs, out)) == 0
    assert not (out / "per_by_model.png").exists()
    assert "install the reporting extra" in capsys.readouterr().out


def test_parameters_are_blank_without_torch(monkeypatch) -> None:
    real_import = builtins.__import__

    def without_model(name, *args, **kwargs):
        if name == "paralysis_pipeline.model":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_model)
    assert reporting._count_parameters(TINY, 2) is None


def test_missing_hybrid_summary_leaves_parameters_blank(inputs, tmp_path) -> None:
    report = _build(inputs, hybrid_summary=tmp_path / "missing-summary.json")
    rows = {r.name: r for r in report["models"]}
    assert rows[reporting.HYBRID_D2].parameters is None
    assert rows[reporting.HYBRID_D0].parameters is None
