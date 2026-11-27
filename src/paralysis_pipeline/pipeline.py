"""Train/tune without test access; freeze a comparison before final test decoding.

python -m paralysis_pipeline.pipeline train \
    --config experiments/tomris-fusion-2026.json --out artifacts/run
python -m paralysis_pipeline.pipeline compare --selection artifacts/run/selection.json --out ...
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
import torch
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
    same_checkpoint,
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


def run_names(plan: dict) -> list[str]:
    names = [r["name"] for r in plan["runs"]]
    if (
        not names
        or len(set(names)) != len(names)
        or any(not n or Path(n).name != n or n in (".", "..") for n in names)
    ):
        raise ValueError("run names must be unique single directory names")
    return names


def validate_experiment(
    dataset: CompactDataset,
    splits: Path,
    metadata: Path,
    protocol: str,
    recording_min_date: str | None = None,
    expected_sessions: list[str] | None = None,
    publication_min_year: int | None = None,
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
    for partition in set(assignments.values()):
        expected = {tid for tid in indexed if assignments.get(tid) == partition}
        if set(dataset.ids(partition, protocol)) != expected:
            raise ValueError("split table changed after dataset indexing")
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
        digest = file_digest(path)
        if hasattr(dataset, "source") and dataset.source["files"].get(path.name) != digest:
            raise ValueError("prepared input differs from the verified 2026 source transform")
        inputs.append({"file": filename, "sha256": digest})
    if len(rates) != 1:
        raise ValueError("mixed input resolutions are not a controlled experiment")
    result = {
        "dataset": getattr(dataset, "dataset_name", "compact"),
        "version": getattr(dataset, "version", "unversioned"),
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
    if hasattr(dataset, "source"):
        result["source_release"] = dataset.source
        if (
            result["metadata_sha256"] != dataset.source["metadata_sha256"]
            or result["splits_sha256"] != dataset.source["splits_sha256"]
        ):
            raise ValueError("2026 metadata/split tables differ from the verified preparation")
    if publication_min_year is not None:
        published = date.fromisoformat(result.get("source_release", {})["publication_date"])
        if published.year < publication_min_year:
            raise ValueError("dataset release does not meet the minimum publication year")
        result["publication_policy"] = {
            "minimum_year": publication_min_year,
            "publication_date": published.isoformat(),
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
    names = run_names(plan)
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
                    plan.get("publication_min_year"),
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
    names = run_names(plan)
    with ExitStack() as stack:
        for name in sorted(names):
            stack.enter_context(FileLock(str(out / f".{name}.training.lock"), timeout=0))
        result = _select_completed(plan, out)
        temporary = out / "selection.json.tmp"
        temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        temporary.replace(out / "selection.json")
        return result


def completed_run(run: Path, device: str = "cpu") -> tuple[tuple, dict]:
    """Validate completion against durable stopping state before selection/test access.

    Callers must hold the worker lock. Original format-1 results remain readable;
    new results also pin the SHA-256 of the selected checkpoint in their summary.
    """
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    checkpoint = load_checkpoint(run / "best.pt", device)
    model, _, _, selected = checkpoint
    last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    history = last["history"]
    if not history:
        raise ValueError("run summary/checkpoint has no completed epoch")
    best_row = min(history, key=lambda r: (r["val_per"], r["train_loss"]))
    identical = (
        "model_config",
        "train_config",
        "provenance",
        "vocabulary",
        "standardizer",
        "train_ids",
        "val_ids",
    )
    if (
        any(selected[k] != last[k] for k in identical)
        or summary["model_config"] != selected["model_config"]
        or summary["train_config"] != selected["train_config"]
        or summary["provenance"] != selected["provenance"]
        or summary["train_ids_sha256"] != ids_digest(selected["train_ids"])
        or summary["val_ids_sha256"] != ids_digest(selected["val_ids"])
        or summary["best_epoch"] != selected["epoch"]
        or selected["epoch"] != best_row["epoch"]
        or summary["val_per"] != selected["val_metrics"]["per"]
        or summary["val_per"] != best_row["val_per"]
        or last["best"] != summary["val_per"]
        or last["best_loss"] != best_row["train_loss"]
        or summary["epochs_run"] != len(history)
        or last["epoch"] != len(history)
        or [r["epoch"] for r in history] != list(range(1, len(history) + 1))
        or summary["parameters"] != sum(p.numel() for p in model.parameters())
        or (
            last.get("best_checkpoint") is not None
            and not same_checkpoint(selected, last["best_checkpoint"])
        )
        or (
            len(history) < last["train_config"]["epochs"]
            and last["stale"] < last["train_config"]["patience"]
        )
        or (
            "checkpoint_sha256" in summary
            and summary["checkpoint_sha256"] != file_digest(run / "best.pt")
        )
    ):
        raise ValueError("run summary/checkpoint differs from completed training state")
    return checkpoint, summary


def _select_completed(plan: dict, out: Path) -> dict:
    summaries, families, membership = {}, {}, None
    for run in plan["runs"]:
        name = run["name"]
        (_, _, _, checkpoint), summary = completed_run(out / name)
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
    return {"selected": families, "runs": summaries, "selection_metric": "validation corpus PER"}


def compare(
    runs: list[Path],
    data: Path,
    splits: Path,
    metadata: Path,
    out: Path,
    device: str = "cpu",
    batch_size: int = 16,
    sessions: list[str] | None = None,
    *,
    selection: Path | None = None,
    controls: list[str] | None = None,
) -> dict:
    """Freeze checkpoints/IDs before the first test feature read; never overwrite a final.

    The on-disk ledger prevents accidental reruns in the same output. It cannot prevent
    intentional reuse of test data in a different directory; research discipline still applies.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    lock_runs = runs
    if selection is not None:
        if runs:
            raise ValueError("supply either explicit runs or a frozen selection")
        root = selection.parent
        saved = json.loads(selection.read_text(encoding="utf-8"))
        plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        registered = set(run_names(plan))
        chosen = list(saved["selected"].values())
        controls = controls or []
        if (
            not chosen
            or not set(chosen) <= registered
            or not set(controls) <= registered
            or len(set(controls)) != len(controls)
        ):
            raise ValueError("selection and controls must name registered runs")
        runs = [root / n for n in dict.fromkeys([*chosen, *controls])]
        lock_runs = [root / n for n in sorted(registered)]
    elif controls is not None:
        raise ValueError("controls require a frozen selection")
    if not runs or len({r.name for r in runs}) != len(runs):
        raise ValueError("comparison needs uniquely named runs")
    seed_everything(TrainConfig(device=device))
    with ExitStack() as stack:
        for run in lock_runs:
            stack.enter_context(FileLock(str(run.parent / f".{run.name}.training.lock"), timeout=0))
        if selection is not None and _select_completed(plan, root) != saved:
            raise ValueError("frozen selection differs from completed validation results")
        # A best.pt can exist during tuning. Only validated completed runs enter a final.
        checkpoints = [completed_run(r, device)[0] for r in runs]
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
                    view,
                    splits,
                    metadata,
                    protocol,
                    policy.get("min_date"),
                    requested,
                    payload["provenance"].get("publication_policy", {}).get("minimum_year"),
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
        if selection is not None:
            ledger["selection_sha256"] = file_digest(selection)
            ledger["controls"] = controls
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
    source = testing.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", type=Path, nargs="+")
    source.add_argument("--selection", type=Path, help="frozen validation selection.json")
    testing.add_argument("--controls", nargs="+", help="additional registered matched controls")
    testing.add_argument("--data", type=Path, default=Path("datasets/voice2026/full"))
    testing.add_argument(
        "--splits", type=Path, default=Path("datasets/voice2026/splits/splits.csv")
    )
    testing.add_argument(
        "--metadata", type=Path, default=Path("datasets/voice2026/metadata/trials.csv")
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
            args.runs or [],
            args.data,
            args.splits,
            args.metadata,
            args.out,
            args.device,
            args.batch_size,
            args.sessions,
            selection=args.selection,
            controls=args.controls,
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
