"""Train/tune without test access; freeze a comparison before final test decoding.

python -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/run
python -m paralysis_pipeline.pipeline compare --runs artifacts/run/gru artifacts/run/asg --out ...
"""

import argparse
import csv
import hashlib
import json
import platform
from contextlib import ExitStack
from dataclasses import asdict
from datetime import date
from pathlib import Path

import h5py
from filelock import FileLock

from paralysis_pipeline.data import session_date
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.evaluate import evaluate, paired_session_bootstrap, write_evaluation
from paralysis_pipeline.model import ModelConfig
from paralysis_pipeline.representations import open_dataset
from paralysis_pipeline.split import TrialRef, check_no_leakage
from paralysis_pipeline.train import (
    TrainConfig,
    ids_digest,
    load_checkpoint,
    seed_everything,
    train,
)


def file_digest(path: Path | str) -> str:
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def recording_sessions(plan: dict) -> list[str] | None:
    """Use acquisition dates, never release/publication dates, to scope an experiment."""
    minimum = plan.get("recording_min_date")
    if minimum is None:
        return plan.get("sessions")
    cutoff = date.fromisoformat(minimum)
    with Path(plan["metadata"]).open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    eligible = set()
    for row in rows:
        recorded = session_date(row["session"])
        if date.fromisoformat(row["date"]) != recorded:
            raise ValueError("metadata recording date differs from neural session date")
        if recorded >= cutoff:
            eligible.add(row["session"])
    requested = plan.get("sessions")
    if requested is not None and (not requested or not set(requested) <= eligible):
        raise ValueError("requested sessions violate recording_min_date")
    chosen = sorted(eligible if requested is None else set(requested))
    if not chosen:
        raise ValueError("no sessions meet recording_min_date")
    return chosen


def validate_experiment(
    dataset: CompactDataset,
    splits: Path,
    metadata: Path,
    protocol: str,
    recording_min_date: str | None = None,
    expected_sessions: list[str] | None = None,
) -> dict:
    """Check complete split metadata without reading any held-out neural features."""
    with splits.open(newline="", encoding="utf-8") as file:
        split_rows = list(csv.DictReader(file))
    assignments = {r["trial_id"]: r[f"split_{protocol}"] for r in split_rows}
    if len(assignments) != len(split_rows):
        raise ValueError("duplicate IDs in split table")
    with metadata.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    refs = [
        TrialRef(r["trial_id"], r["session"], int(r["block"]), r["source_split"], r["sentence"])
        for r in rows
    ]
    check_no_leakage(refs, assignments, protocol)
    by_id = {r.trial_id: r for r in refs}
    if len(by_id) != len(refs):
        raise ValueError("duplicate IDs in trial metadata")
    indexed = dataset.ids()
    actual_sessions = set(dataset.sessions(indexed))
    if expected_sessions is not None and actual_sessions != set(expected_sessions):
        missing = sorted(set(expected_sessions) - actual_sessions)
        extra = sorted(actual_sessions - set(expected_sessions))
        raise ValueError(
            "input sessions differ from requested scope: "
            f"{len(missing)} missing, {len(extra)} extra"
        )
    expected_scope = set(expected_sessions) if expected_sessions is not None else actual_sessions
    expected_ids = {r.trial_id for r in refs if r.session in expected_scope}
    indexed_labelled = {tid for tid in indexed if dataset.info(tid).labelled}
    missing_ids = expected_ids - indexed_labelled
    extra_ids = indexed_labelled - expected_ids
    if missing_ids or extra_ids:
        raise ValueError(
            f"labelled dataset trials differ from metadata: {len(missing_ids)} missing, "
            f"{len(extra_ids)} extra"
        )
    for tid in indexed_labelled:
        info, ref = dataset.info(tid), by_id[tid]
        if (info.session, info.block, info.source_split) != (
            ref.session,
            ref.block,
            ref.source_split,
        ):
            raise ValueError("trial metadata does not match indexed dataset")
    rates = set()
    inputs = []
    for path in sorted({dataset.info(tid).path for tid in indexed}):
        if hasattr(dataset, "representation"):
            rates.add(dataset.bin_ms)
            filename = f"{path.parent.name}/{path.name}"
        else:
            with h5py.File(path, "r") as file:
                rates.add(int(file.attrs["bin_ms"]))
            filename = path.name
        inputs.append({"file": filename, "sha256": file_digest(path)})
    if len(rates) != 1:
        raise ValueError("mixed input resolutions are not a controlled experiment")
    result = {
        "dataset": "b2t25",
        "version": "data-v1",
        "protocol": protocol,
        "splits_sha256": file_digest(splits),
        "metadata_sha256": file_digest(metadata),
        "inputs": inputs,
        "bin_ms": rates.pop(),
        "representation": getattr(dataset, "representation", "int8-dequantized"),
        "stride": 1,
        "dropped_trials": [],
        "indexed_ids_sha256": ids_digest(indexed),
        "python": platform.python_version(),
    }
    if recording_min_date is not None:
        cutoff = date.fromisoformat(recording_min_date)
        sessions = dataset.sessions(indexed)
        dates = [session_date(s) for s in sessions]
        if not dates or min(dates) < cutoff:
            raise ValueError("dataset contains recordings before recording_min_date")
        result["recording_policy"] = {
            "min_date": cutoff.isoformat(),
            "first_recording": min(dates).isoformat(),
            "last_recording": max(dates).isoformat(),
            "sessions": sessions,
        }
    return result


def train_plan(
    config_path: Path,
    out: Path,
    device: str | None = None,
    *,
    resume: bool = False,
    only: list[str] | None = None,
) -> dict:
    plan = json.loads(config_path.read_text(encoding="utf-8"))
    scoped_sessions = recording_sessions(plan)
    protocol = plan.get("protocol", "standard")
    runs = plan["runs"]
    names = [r["name"] for r in runs]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not n or Path(n).name != n or n in (".", "..") for n in names)
    ):
        raise ValueError("run names must be unique single directory names")
    if only is not None:
        if not resume or not only or len(set(only)) != len(only) or not set(only) <= set(names):
            raise ValueError("worker selection requires --resume and unique registered run names")
        runs = [r for r in runs if r["name"] in only]
    parsed = [
        (
            r["name"],
            ModelConfig(**r.get("model", {})),
            TrainConfig(**(r.get("training", {}) | ({"device": device} if device else {}))),
        )
        for r in runs
    ]
    with ExitStack() as stack:
        datasets, provenances = {}, {}
        for run in runs:
            kind = run.get("representation", plan.get("representation", "compact80"))
            if kind not in datasets:
                datasets[kind] = stack.enter_context(
                    open_dataset(plan["data"], plan["splits"], kind, scoped_sessions)
                )
                provenances[kind] = validate_experiment(
                    datasets[kind],
                    Path(plan["splits"]),
                    Path(plan["metadata"]),
                    protocol,
                    plan.get("recording_min_date"),
                    scoped_sessions,
                )
        dataset = next(iter(datasets.values()))
        train_ids, val_ids = dataset.ids("train", protocol), dataset.ids("val", protocol)
        if not train_ids or not val_ids:
            raise ValueError("selected data needs both train and val trials")
        for view in datasets.values():
            if set(view.ids("train", protocol)) != set(train_ids) or set(
                view.ids("val", protocol)
            ) != set(val_ids):
                raise ValueError("representation views must use the same train/validation IDs")
        if resume:
            saved_plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
            if saved_plan != plan:
                raise ValueError("cannot resume a changed experiment plan")
        else:
            out.mkdir(parents=True, exist_ok=False)
            (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        summaries = {}
        for run, (name, model, training) in zip(runs, parsed, strict=True):
            kind = run.get("representation", plan.get("representation", "compact80"))
            dataset, provenance = datasets[kind], provenances[kind]
            print(f"Training {name}: {asdict(model)}", flush=True)
            with FileLock(str(out / f".{name}.training.lock"), timeout=0):
                summaries[name] = train(
                    dataset,
                    train_ids,
                    val_ids,
                    out / name,
                    model,
                    training,
                    provenance,
                    resume=resume and (out / name / "last.pt").exists(),
                )
        if only is not None:
            return {"runs": summaries, "selection_pending": True}
        return select_plan(config_path, out)


def select_plan(config_path: Path, out: Path) -> dict:
    """Collect completed worker runs; select on validation only, after every run exists."""
    plan = json.loads(config_path.read_text(encoding="utf-8"))
    if json.loads((out / "plan.json").read_text(encoding="utf-8")) != plan:
        raise ValueError("selection plan differs from saved experiment")
    summaries, families, membership = {}, {}, None
    for run in plan["runs"]:
        name = run["name"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("invalid registered run name")
        summary = json.loads((out / name / "summary.json").read_text(encoding="utf-8"))
        _, _, _, checkpoint = load_checkpoint(out / name / "best.pt")
        expected = asdict(TrainConfig(**run.get("training", {})))
        actual = summary["train_config"].copy()
        expected.pop("device")
        actual.pop("device")
        if (
            summary["model_config"] != asdict(ModelConfig(**run.get("model", {})))
            or expected != actual
            or summary["val_per"] != checkpoint["val_metrics"]["per"]
            or summary["provenance"] != checkpoint["provenance"]
        ):
            raise ValueError("run summary/checkpoint differs from the registered configuration")
        identity = (
            summary["train_ids_sha256"],
            summary["val_ids_sha256"],
            summary["provenance"]["splits_sha256"],
            summary["provenance"]["protocol"],
        )
        if membership is not None and identity != membership:
            raise ValueError("worker runs have different split membership")
        membership = identity
        summaries[name] = summary
        family = run.get("family", name)
        current = families.get(family)
        if current is None or summary["val_per"] < summaries[current]["val_per"]:
            families[family] = name
    result = {"selected": families, "runs": summaries, "selection_metric": "validation corpus PER"}
    temporary = out / "selection.json.tmp"
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(out / "selection.json")
    return result


def compare(
    runs: list[Path],
    data: Path,
    splits: Path,
    metadata: Path,
    out: Path,
    device: str = "cpu",
    batch_size: int = 16,
    sessions: list[str] | None = None,
) -> dict:
    """Freeze checkpoints/IDs before the first test feature read; never overwrite a final.

    The on-disk ledger prevents accidental reruns in the same output. It cannot prevent
    intentional reuse of test data in a different directory; research discipline still applies.
    """
    if not runs or len({r.name for r in runs}) != len(runs):
        raise ValueError("comparison needs uniquely named runs")
    seed_everything(TrainConfig(device=device))
    with ExitStack() as stack:
        for run in runs:
            stack.enter_context(FileLock(str(run.parent / f".{run.name}.training.lock"), timeout=0))
            # A best.pt can exist during tuning. Only completed runs may enter a final.
            json.loads((run / "summary.json").read_text(encoding="utf-8"))
        checkpoints = [load_checkpoint(r / "best.pt", device) for r in runs]
        protocol = checkpoints[0][3]["provenance"]["protocol"]
        datasets, provenances = [], []
        for _, _, _, payload in checkpoints:
            kind = payload["provenance"]["representation"]
            kind = "compact80" if kind == "int8-dequantized" else kind
            policy = payload["provenance"].get("recording_policy", {})
            requested = sessions if sessions is not None else policy.get("sessions")
            view = stack.enter_context(open_dataset(data, splits, kind, requested))
            datasets.append(view)
            provenances.append(
                validate_experiment(
                    view, splits, metadata, protocol, policy.get("min_date"), requested
                )
            )
        test_ids = sorted(datasets[0].ids("test", protocol))
        if not test_ids:
            raise ValueError("no test trials in the selected data")
        for (_, _, _, payload), dataset, provenance in zip(
            checkpoints, datasets, provenances, strict=True
        ):
            if sorted(dataset.ids("test", protocol)) != test_ids:
                raise ValueError("representation views must use identical final test IDs")
            if payload["provenance"] != provenance:
                raise ValueError("checkpoint input/split provenance differs from evaluation")
            if payload["train_ids"] != dataset.ids("train", protocol) or payload[
                "val_ids"
            ] != dataset.ids("val", protocol):
                raise ValueError("training/validation membership changed")
            if set(test_ids) & (set(payload["train_ids"]) | set(payload["val_ids"])):
                raise ValueError("test overlaps checkpoint training/validation")
        ledger = {
            "status": "started",
            "test_ids": test_ids,
            "test_ids_sha256": ids_digest(test_ids),
            "protocol": protocol,
            "checkpoints": {r.name: file_digest(r / "best.pt") for r in runs},
        }
        out.mkdir(parents=True, exist_ok=False)
        ledger_path = out / "comparison.json"
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        results, baseline_records, paired = {}, None, {}
        for run, (model, vocab, scaler, payload), dataset, provenance in zip(
            runs, checkpoints, datasets, provenances, strict=True
        ):
            metrics, records = evaluate(model, dataset, test_ids, vocab, scaler, batch_size, device)
            metrics |= {
                "protocol": protocol,
                "split": "test",
                "decoder": "greedy_ctc",
                "includes_word_boundary": True,
                "test_ids_sha256": ids_digest(test_ids),
                "selected_epoch": payload["epoch"],
                "val_per": payload["val_metrics"]["per"],
                "model_config": payload["model_config"],
                "model_name": model.config.display_name,
                "provenance": provenance,
            }
            write_evaluation(out / run.name, metrics, records)
            results[run.name] = metrics
            if baseline_records is None:
                baseline_records = records
            else:
                paired[run.name] = paired_session_bootstrap(baseline_records, records)
        ledger |= {
            "status": "complete",
            "results": results,
            "paired_against": runs[0].name,
            "paired_session_bootstrap": paired,
        }
        ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        return ledger


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train/tune on train and val only")
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--out", type=Path, required=True)
    training.add_argument("--device", choices=("cpu", "cuda"))
    training.add_argument("--resume", action="store_true")
    training.add_argument(
        "--only", nargs="+", help="registered run names for this independent worker"
    )
    selection = commands.add_parser(
        "select", help="collect completed workers; select using val only"
    )
    selection.add_argument("--config", type=Path, required=True)
    selection.add_argument("--out", type=Path, required=True)
    testing = commands.add_parser("compare", help="freeze a final, paired test comparison")
    testing.add_argument("--runs", type=Path, nargs="+", required=True)
    testing.add_argument("--data", type=Path, default=Path("datasets/b2t25/full"))
    testing.add_argument("--splits", type=Path, default=Path("datasets/b2t25/splits/splits.csv"))
    testing.add_argument(
        "--metadata", type=Path, default=Path("datasets/b2t25/metadata/trials.csv")
    )
    testing.add_argument("--out", type=Path, required=True)
    testing.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    testing.add_argument("--batch-size", type=int, default=16)
    testing.add_argument("--sessions", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "train":
        result = train_plan(args.config, args.out, args.device, resume=args.resume, only=args.only)
    elif args.command == "select":
        result = select_plan(args.config, args.out)
    else:
        result = compare(
            args.runs,
            args.data,
            args.splits,
            args.metadata,
            args.out,
            args.device,
            args.batch_size,
            args.sessions,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
