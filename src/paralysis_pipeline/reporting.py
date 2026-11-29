"""Model comparison tables and charts for the article, from frozen evaluation outputs only.

Usage (from the repository root, after unzipping the ``results-hybrid-test`` release)::

    python -m paralysis_pipeline.reporting --out artifacts/report

Nothing is trained or decoded. Inputs:

* Tomris-Hybrid track A1: ``decode-A1/decoded.jsonl`` (D2 lexicon + LM) and the greedy
  ``predictions.jsonl`` (D0) with their ``metrics.json``, plus the training ``summary.json``
  for the parameter count.
* The 2026 baselines (GRU-96, GRU-112, Tomris-Preview, Tomris-Fusion): the frozen audit
  record ``docs/evidence/voice-2026-audit.json``, which holds every comparison ledger and the
  registered three-seed groups. Optional per-trial seed-0 ``predictions.jsonl`` files
  (``--predictions LABEL=PATH``, written by ``run``) add a separate ``LABEL (seed 0)`` row
  with bootstrap intervals and a per-day column. The intervals belong to that one seed, so
  they are never attached to the three-seed mean row.

Before any table is written, every per-trial file must cover exactly the frozen test IDs of
``datasets/voice2026/splits/splits.csv``, every ledger must carry the same test-ID digest,
and every trial must join to ``metadata/trials.csv``. Any difference is an error.

Outputs below ``--out``: ``comparison.md``, ``comparison.csv``, ``per_day.csv``,
``report.json`` and, with matplotlib (``reporting`` extra), ``per_by_model.{png,svg}`` and
``per_by_day.{png,svg}``.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from paralysis_pipeline import intervals
from paralysis_pipeline.run import per_day_breakdown

HYBRID_TEST = Path("artifacts/tomris-hybrid-test")
DEFAULT_DECODED = HYBRID_TEST / "decode-A1/decoded.jsonl"
DEFAULT_GREEDY = HYBRID_TEST / "ft-hybrid-trainval-s0-test-A1/predictions.jsonl"
DEFAULT_HYBRID_SUMMARY = Path("artifacts/tomris-hybrid-ft/ft-hybrid-trainval-s0/summary.json")
DEFAULT_LEDGER = Path("docs/evidence/voice-2026-audit.json")
DEFAULT_METADATA = Path("datasets/voice2026/metadata/trials.csv")
DEFAULT_SPLITS = Path("datasets/voice2026/splits/splits.csv")
DEFAULT_OUT = Path("artifacts/report")
# Display name -> registered three-seed group in the audit record's ``seed_summaries``.
BASELINE_FAMILIES = {
    "GRU (width 96)": "gru",
    "GRU (width 112)": "gru112",
    "Tomris-Fusion": "tomris-fusion",
    "Tomris-Preview": "tomris-preview",
}
HYBRID_D2 = "Tomris-Hybrid (A1, D2 LM)"
HYBRID_D0 = "Tomris-Hybrid (A1, D0 greedy)"
SEED0_SUFFIX = " (seed 0)"
TOLERANCE = 1e-9


class ReportError(ValueError):
    """Inputs are inconsistent; no report is written."""


@dataclass
class ModelRow:
    name: str
    protocol: str
    seeds: int
    per: float
    wer: float | None
    parameters: int | None
    n_trials: int
    n_reference: int
    per_sd: float | None = None
    """Sample SD of test PER across seeds."""
    ci_session: list[float] | None = None
    ci_trial: list[float] | None = None
    per_seed: dict[str, float] = field(default_factory=dict)

    @property
    def success(self) -> float:
        return 1.0 - self.per


def read_jsonl(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as file:
            return [json.loads(line) for line in file if line.strip()]
    except OSError as error:
        raise ReportError(f"cannot read {path}: {error}") from error


def frozen_test_ids(splits: Path) -> set[str]:
    with splits.open(newline="", encoding="utf-8") as file:
        ids = {r["trial_id"] for r in csv.DictReader(file) if r["split_standard"] == "test"}
    if not ids:
        raise ReportError(f"{splits}: no test trials")
    return ids


def ids_digest(ids) -> str:
    from paralysis_pipeline.pipeline import ids_digest as digest

    return digest(sorted(ids))


def check_test_ids(name: str, records: Sequence[dict], expected: set[str]) -> None:
    ids = [r["trial_id"] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != expected:
        missing, extra = len(expected - set(ids)), len(set(ids) - expected)
        raise ReportError(
            f"{name}: test trial IDs differ from the frozen split "
            f"({missing} missing, {extra} extra, {len(ids) - len(set(ids))} duplicated)"
        )


def join_metadata(records: Sequence[dict], metadata: Path) -> dict[str, dict]:
    """Return ``session -> {date, post_implant_day}`` after checking every trial joins."""
    with metadata.open(newline="", encoding="utf-8") as file:
        rows = {r["trial_id"]: r for r in csv.DictReader(file)}
    days: dict[str, dict] = {}
    for record in records:
        row = rows.get(record["trial_id"])
        if row is None or row["session"] != record["session"]:
            raise ReportError(f"{record['trial_id']}: no matching row in {metadata}")
        days[row["session"]] = {
            "date": row["date"],
            "post_implant_day": int(row["post_implant_day"]),
        }
    return days


def _check_metric(name: str, recomputed: float, reported: float | None) -> None:
    if reported is not None and abs(recomputed - reported) > TOLERANCE:
        raise ReportError(f"{name}: recomputed {recomputed:.6f} differs from {reported:.6f}")


def _corpus(records: Sequence[dict], errors_key: str) -> tuple[float, int]:
    tokens = sum(len(r["reference"]) for r in records)
    return sum(int(r[errors_key]) for r in records) / tokens, tokens


def _interval(records, metric, cluster, resamples, seed) -> list[float]:
    return intervals.bootstrap_interval(records, metric, cluster, resamples=resamples, seed=seed)[
        "ci"
    ]


def per_trial_row(
    name: str,
    protocol: str,
    records: Sequence[dict],
    metric: str,
    *,
    parameters: int | None,
    resamples: int,
    seed: int,
    reported_per: float | None = None,
    reported_wer: float | None = None,
) -> ModelRow:
    errors_key = intervals.METRICS[metric][0]
    per, tokens = _corpus(records, errors_key)
    _check_metric(f"{name} PER", per, reported_per)
    wer = None
    if metric == "system_per":
        wer = sum(r["word_errors"] for r in records) / sum(
            len(r["reference_words"]) for r in records
        )
        _check_metric(f"{name} WER", wer, reported_wer)
    return ModelRow(
        name,
        protocol,
        1,
        per,
        wer,
        parameters,
        len(records),
        tokens,
        ci_session=_interval(records, metric, "session", resamples, seed),
        ci_trial=_interval(records, metric, "trial", resamples, seed),
    )


def _count_parameters(model_config: dict, n_sessions: int) -> int | None:
    try:
        from paralysis_pipeline.model import ModelConfig, PhonemeDecoder
    except ImportError:  # torch is optional; the count is then left blank
        return None
    model = PhonemeDecoder(ModelConfig(**model_config), n_sessions)
    return sum(p.numel() for p in model.parameters())


def baseline_rows(ledger: Path, test_ids: set[str], n_train_sessions: int) -> list[ModelRow]:
    """Three-seed baseline rows from the frozen audit record of all comparison ledgers."""
    record = json.loads(ledger.read_text(encoding="utf-8"))
    try:
        comparisons, groups = record["final_comparisons"], record["seed_summaries"]
    except KeyError as error:
        raise ReportError(f"{ledger}: expected final_comparisons and seed_summaries") from error
    expected_digest = ids_digest(test_ids)
    results: dict[str, dict] = {}
    for label, comparison in comparisons.items():
        if comparison.get("test_ids_sha256") != expected_digest or comparison.get(
            "test_ids_count"
        ) != len(test_ids):
            raise ReportError(f"{ledger}: comparison {label!r} used different test trial IDs")
        results |= comparison["results"]
    rows = []
    for name, family in BASELINE_FAMILIES.items():
        runs = groups.get(family, {}).get("runs", [])
        if not runs or any(r not in results for r in runs):
            raise ReportError(f"{ledger}: seed group {family!r} is missing runs")
        pers = {r: results[r]["per"] for r in runs}
        _check_metric(
            f"{name} mean PER", statistics.mean(pers.values()), groups[family].get("mean_per")
        )
        first = results[runs[0]]
        tokens = {results[r]["n_reference"] for r in runs}
        if len(tokens) != 1:
            raise ReportError(f"{ledger}: {family!r} runs scored different reference tokens")
        rows.append(
            ModelRow(
                name,
                f"{len(runs)}-seed mean, train-only, greedy CTC",
                len(runs),
                statistics.mean(pers.values()),
                None,
                _count_parameters(first["model_config"], n_train_sessions),
                first["n_trials"],
                tokens.pop(),
                per_sd=statistics.stdev(pers.values()) if len(pers) > 1 else None,
                per_seed=pers,
            )
        )
    return rows


def per_day_table(
    series: dict[str, tuple[Sequence[dict], str]], days: dict[str, dict]
) -> list[dict]:
    """One row per test day with each per-trial model's corpus PER (reuses run's helper)."""
    by_model = {
        name: {r["session"]: r for r in per_day_breakdown(records, errors_key=key)}
        for name, (records, key) in series.items()
    }
    table = []
    for session in sorted(days):
        row = {"session": session, **days[session]}
        for name, rows in by_model.items():
            row[name] = rows[session]["per"]
        table.append(row)
    return table


def _percent(value: float | None) -> str:
    return "" if value is None else f"{value * 100:.2f}%"


def _range(bounds: list[float] | None) -> str:
    return "" if bounds is None else f"{bounds[0] * 100:.2f}–{bounds[1] * 100:.2f}%"


def markdown_tables(rows: Sequence[ModelRow], days: Sequence[dict]) -> str:
    lines = [
        "| Model | Protocol / decoder | Test PER | Success (1 − PER) | WER | PER 95% CI "
        "(6 days) | PER 95% CI (trials) | Seed SD (pp) | Parameters |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        sd = "" if row.per_sd is None else f"{row.per_sd * 100:.2f}"
        params = "" if row.parameters is None else f"{row.parameters:,}"
        lines.append(
            f"| {row.name} | {row.protocol} | {_percent(row.per)} | {_percent(row.success)} | "
            f"{_percent(row.wer)} | {_range(row.ci_session)} | {_range(row.ci_trial)} | "
            f"{sd} | {params} |"
        )
    models = [k for k in days[0] if k not in ("session", "date", "post_implant_day")]
    lines += [
        "",
        "| Test day | Post-implant day | " + " | ".join(models) + " |",
        "|---|---:|" + "---:|" * len(models),
    ]
    for day in days:
        cells = " | ".join(_percent(day[m]) for m in models)
        lines.append(f"| {day['date']} | {day['post_implant_day']} | {cells} |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_charts(rows: Sequence[ModelRow], days: Sequence[dict], out: Path) -> list[str]:
    """Write the PER bar chart and per-day line chart; return the written file names."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    ordered = sorted(rows, key=lambda r: r.per)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    errors = [
        [
            (r.per - r.ci_session[0]) * 100 if r.ci_session else (r.per_sd or 0) * 100
            for r in ordered
        ],
        [
            (r.ci_session[1] - r.per) * 100 if r.ci_session else (r.per_sd or 0) * 100
            for r in ordered
        ],
    ]
    axis.barh(
        [r.name for r in ordered],
        [r.per * 100 for r in ordered],
        xerr=errors,
        color=["#1f6feb" if r.name.startswith("Tomris-Hybrid") else "#8b949e" for r in ordered],
        capsize=3,
    )
    axis.invert_yaxis()
    axis.set_xlabel("Test phoneme error rate (%), lower is better")
    axis.set_title(f"Frozen 2026 test split ({rows[0].n_trials:,} trials)")
    axis.grid(axis="x", alpha=0.3)
    figure.text(
        0.01,
        0.01,
        "Error bars: session-bootstrap 95% CI (one seed) or SD across three seeds",
        fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    for suffix in ("png", "svg"):
        figure.savefig(out / f"per_by_model.{suffix}", dpi=150)
        written.append(f"per_by_model.{suffix}")
    plt.close(figure)

    models = [k for k in days[0] if k not in ("session", "date", "post_implant_day")]
    figure, axis = plt.subplots(figsize=(8, 4.5))
    x = [d["post_implant_day"] for d in days]
    for name in models:
        axis.plot(x, [d[name] * 100 for d in days], marker="o", label=name)
    axis.set_xticks(x, [f"{d['date'][5:]}\nday {d['post_implant_day']}" for d in days])
    axis.set_ylabel("Test PER (%)")
    axis.set_title("Per test day")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    for suffix in ("png", "svg"):
        figure.savefig(out / f"per_by_day.{suffix}", dpi=150)
        written.append(f"per_by_day.{suffix}")
    plt.close(figure)
    return written


def build_report(
    *,
    decoded: Path,
    greedy: Path,
    hybrid_summary: Path,
    ledger: Path,
    metadata: Path,
    splits: Path,
    predictions: dict[str, Path],
    resamples: int = 10_000,
    seed: int = 0,
) -> dict:
    test_ids = frozen_test_ids(splits)
    with splits.open(newline="", encoding="utf-8") as file:
        n_train_sessions = len(
            {
                r["trial_id"].split("_")[0]
                for r in csv.DictReader(file)
                if r["split_standard"] == "train"
            }
        )
    decoded_records, greedy_records = read_jsonl(decoded), read_jsonl(greedy)
    per_trial = {HYBRID_D2: decoded_records, HYBRID_D0: greedy_records}
    unknown = set(predictions) - set(BASELINE_FAMILIES)
    if unknown:
        raise ReportError(
            f"unknown baseline labels {sorted(unknown)}; use {list(BASELINE_FAMILIES)}"
        )
    per_trial |= {name + SEED0_SUFFIX: read_jsonl(path) for name, path in predictions.items()}
    for name, records in per_trial.items():
        check_test_ids(name, records, test_ids)
    days = join_metadata([r for records in per_trial.values() for r in records], metadata)

    decode_metrics = json.loads((decoded.parent / "metrics.json").read_text(encoding="utf-8"))
    greedy_metrics_path = greedy.parent / "metrics.json"
    greedy_metrics = (
        json.loads(greedy_metrics_path.read_text(encoding="utf-8"))
        if greedy_metrics_path.exists()
        else {}
    )
    parameters = (
        json.loads(hybrid_summary.read_text(encoding="utf-8")).get("parameters")
        if hybrid_summary.exists()
        else None
    )
    rows = [
        per_trial_row(
            HYBRID_D2,
            "1 seed, train+val, lexicon + FineWeb 3-gram LM",
            decoded_records,
            "system_per",
            parameters=parameters,
            resamples=resamples,
            seed=seed,
            reported_per=decode_metrics.get("system_per"),
            reported_wer=decode_metrics.get("wer"),
        ),
        per_trial_row(
            HYBRID_D0,
            "1 seed, train+val, greedy CTC",
            greedy_records,
            "per",
            parameters=parameters,
            resamples=resamples,
            seed=seed,
            reported_per=greedy_metrics.get("per", decode_metrics.get("neural_per")),
        ),
    ]
    baselines = baseline_rows(ledger, test_ids, n_train_sessions)
    rows += baselines
    rows += [
        per_trial_row(
            row.name + SEED0_SUFFIX,
            "1 seed (s0), train-only, greedy CTC, per-trial predictions",
            per_trial[row.name + SEED0_SUFFIX],
            "per",
            parameters=row.parameters,
            resamples=resamples,
            seed=seed,
        )
        for row in baselines
        if row.name in predictions
    ]
    series = {
        name: (records, "system_errors" if name == HYBRID_D2 else "errors")
        for name, records in per_trial.items()
    }
    return {
        "test_ids_sha256": ids_digest(test_ids),
        "n_test_trials": len(test_ids),
        "bootstrap": {"resamples": resamples, "seed": seed, "level": 0.95},
        "models": sorted(rows, key=lambda r: r.per),
        "per_day": per_day_table(series, days),
        "sources": {
            "decoded": decoded.as_posix(),
            "greedy": greedy.as_posix(),
            "ledger": ledger.as_posix(),
            "predictions": {k: v.as_posix() for k, v in predictions.items()},
        },
    }


def write_report(report: dict, out: Path, *, charts: bool = True) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    rows, days = report["models"], report["per_day"]
    (out / "comparison.md").write_text(markdown_tables(rows, days), encoding="utf-8")
    _write_csv(
        out / "comparison.csv",
        [
            {
                "model": r.name,
                "protocol": r.protocol,
                "seeds": r.seeds,
                "per": r.per,
                "success": r.success,
                "wer": r.wer,
                "ci_session_low": r.ci_session[0] if r.ci_session else None,
                "ci_session_high": r.ci_session[1] if r.ci_session else None,
                "ci_trial_low": r.ci_trial[0] if r.ci_trial else None,
                "ci_trial_high": r.ci_trial[1] if r.ci_trial else None,
                "per_sd": r.per_sd,
                "parameters": r.parameters,
                "n_trials": r.n_trials,
                "n_reference": r.n_reference,
            }
            for r in rows
        ],
    )
    _write_csv(out / "per_day.csv", days)
    payload = report | {"models": [asdict(r) | {"success": r.success} for r in rows]}
    (out / "report.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    written = ["comparison.md", "comparison.csv", "per_day.csv", "report.json"]
    return written + (write_charts(rows, days, out) if charts else [])


def _labelled_path(text: str) -> tuple[str, Path]:
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError("expected LABEL=PATH")
    return label, Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--decoded", type=Path, default=DEFAULT_DECODED)
    parser.add_argument("--greedy", type=Path, default=DEFAULT_GREEDY)
    parser.add_argument("--hybrid-summary", type=Path, default=DEFAULT_HYBRID_SUMMARY)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--splits", type=Path, default=DEFAULT_SPLITS)
    parser.add_argument(
        "--predictions",
        type=_labelled_path,
        action="append",
        default=[],
        metavar="LABEL=PATH",
        help=f"per-trial baseline predictions.jsonl; LABEL is one of {list(BASELINE_FAMILIES)}",
    )
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-charts", action="store_true")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    try:
        report = build_report(
            decoded=args.decoded,
            greedy=args.greedy,
            hybrid_summary=args.hybrid_summary,
            ledger=args.ledger,
            metadata=args.metadata,
            splits=args.splits,
            predictions=dict(args.predictions),
            resamples=args.resamples,
            seed=args.seed,
        )
    except (ReportError, OSError) as error:
        print(f"error: {error}")
        return 1
    written = write_report(report, args.out, charts=not args.no_charts)
    print(markdown_tables(report["models"], report["per_day"]), end="")
    if not args.no_charts and not any(name.endswith(".png") for name in written):
        print("charts skipped: install the reporting extra (matplotlib)")
    print(f"wrote {', '.join(written)} to {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
