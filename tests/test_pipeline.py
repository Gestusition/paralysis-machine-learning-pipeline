import json
import shutil
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from paralysis_pipeline import pipeline
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.evaluate import evaluate
from paralysis_pipeline.model import ModelConfig
from paralysis_pipeline.preprocessing import SessionStandardizer
from paralysis_pipeline.train import TrainConfig, load_checkpoint, save_checkpoint, train


@pytest.mark.integration
def test_train_select_restore_and_paired_final_without_test_leakage(
    experiment, tmp_path, monkeypatch
):
    path, config = experiment
    seen = []
    original = CompactDataset.load

    def record_load(self, tid):
        seen.append(tid)
        return original(self, tid)

    monkeypatch.setattr(CompactDataset, "load", record_load)
    selection = pipeline.train_plan(path, tmp_path / "run")
    with CompactDataset(config["data"], config["splits"]) as ds:
        assert not set(seen) & set(ds.ids("test"))
        assert set(seen) <= set(ds.ids("train")) | set(ds.ids("val"))
    assert selection["selected"] == {"proposed": "asg"}
    run = tmp_path / "run/asg"
    model, vocab, scaler, payload = load_checkpoint(run / "best.pt")
    assert payload["epoch"] in (1, 2)
    assert scaler.fitted_sessions == frozenset(vocab.sessions)
    comparison = pipeline.compare(
        [run],
        Path(config["data"]),
        Path(config["splits"]),
        Path(config["metadata"]),
        tmp_path / "final",
    )
    assert comparison["status"] == "complete"
    records = [
        json.loads(line)
        for line in (tmp_path / "final/asg/predictions.jsonl").read_text().splitlines()
    ]
    assert {r["trial_id"] for r in records} == set(comparison["test_ids"])
    with pytest.raises(FileExistsError):
        pipeline.compare(
            [run],
            Path(config["data"]),
            Path(config["splits"]),
            Path(config["metadata"]),
            tmp_path / "final",
        )
    with CompactDataset(config["data"], config["splits"]) as ds:
        with pytest.raises(ValueError, match="batch_size"):
            evaluate(model, ds, ds.ids("val"), vocab, scaler, 0)
    changed = dict(payload)
    changed["format_version"] = 99
    save_checkpoint(tmp_path / "bad.pt", changed)
    with pytest.raises(ValueError, match="version"):
        load_checkpoint(tmp_path / "bad.pt")


@pytest.mark.integration
def test_seeded_reproducibility_and_chronological_unseen_sessions(experiment, tmp_path):
    path, config = experiment
    config["protocol"] = "chronological"
    config["runs"][0]["model"]["architecture"] = "gru"
    config["runs"][0]["training"]["epochs"] = 1
    path.write_text(json.dumps(config))
    pipeline.train_plan(path, tmp_path / "first", "cpu")
    pipeline.train_plan(path, tmp_path / "second")
    a = load_checkpoint(tmp_path / "first/asg/best.pt")
    b = load_checkpoint(tmp_path / "second/asg/best.pt")
    for name, value in a[3]["weights"].items():
        torch.testing.assert_close(value, b[3]["weights"][name], rtol=0, atol=0)
    assert all("2025" not in session for session in a[1].sessions)
    assert a[1].index("t15.2025.03.14") == a[1].unseen_index
    pipeline.compare(
        [tmp_path / "first/asg"],
        Path(config["data"]),
        Path(config["splits"]),
        Path(config["metadata"]),
        tmp_path / "chronological",
    )


def test_normalizer_serialization(experiment):
    _, config = experiment
    with CompactDataset(config["data"], config["splits"]) as ds:
        scaler = SessionStandardizer().fit(ds.iter_trials(ds.ids("train")))
        restored = SessionStandardizer.from_json(scaler.to_json())
        trial = ds.load(ds.ids("train")[0])
        unknown = replace(trial, session="t15.2026.01.01")
        for item in (trial, unknown):
            np.testing.assert_array_equal(
                scaler.transform_trial(item).features, restored.transform_trial(item).features
            )
        bad = json.loads(scaler.to_json())
        bad["pooled"]["std"][0] = 0
        with pytest.raises(ValueError, match="invalid"):
            SessionStandardizer.from_json(json.dumps(bad))
    with pytest.raises(RuntimeError, match="unfitted"):
        SessionStandardizer().to_json()


@pytest.mark.parametrize("names", [[], ["same", "same"], [".."], ["a/b"], [""]])
def test_plan_names_rejected(experiment, tmp_path, names):
    path, config = experiment
    config["runs"] = [{"name": n} for n in names]
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="names"):
        pipeline.train_plan(path, tmp_path / "out")


def test_split_and_dataset_tampering_rejected(experiment, tmp_path):
    _, config = experiment
    splits, meta = Path(config["splits"]), Path(config["metadata"])
    with CompactDataset(config["data"], splits) as ds:
        original = splits.read_text()
        splits.write_text(original + original.splitlines()[1] + "\n")
        with pytest.raises(ValueError, match="duplicate"):
            pipeline.validate_experiment(ds, splits, meta, "standard")
        splits.write_text(original)
        text = meta.read_text()
        meta.write_text(text.replace("t15.2023.08.13,", "t15.2023.08.14,"))
        with pytest.raises(ValueError, match="metadata"):
            pipeline.validate_experiment(ds, splits, meta, "standard")
        meta.write_text(text)
        file = sorted(Path(config["data"]).glob("*.h5"))[0]
        with h5py.File(file, "r+") as h5:
            h5.attrs["bin_ms"] = 20
        with pytest.raises(ValueError, match="mixed"):
            pipeline.validate_experiment(ds, splits, meta, "standard")


def test_valid_split_replacement_cannot_leave_stale_cached_membership(experiment):
    import csv

    from paralysis_pipeline.split import assign_standard

    _, plan = experiment
    splits, metadata = Path(plan["splits"]), Path(plan["metadata"])
    with CompactDataset(plan["data"], splits) as ds:
        with metadata.open(newline="") as file:
            refs = [
                pipeline.TrialRef(
                    r["trial_id"], r["session"], int(r["block"]), r["source_split"], r["sentence"]
                )
                for r in csv.DictReader(file)
            ]
        replacement = assign_standard(refs, fraction=0.5, seed=11)
        pipeline.check_no_leakage(refs, replacement, "standard")
        with splits.open(newline="") as file:
            rows = list(csv.DictReader(file))
        with splits.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(r | {"split_standard": replacement[r["trial_id"]]} for r in rows)
        with pytest.raises(ValueError, match="after dataset indexing"):
            pipeline.validate_experiment(ds, splits, metadata, "standard")


def test_validation_rejects_missing_metadata_trials_and_requested_sessions(experiment, tmp_path):
    _, config = experiment
    source = Path(config["data"])
    splits, metadata = Path(config["splits"]), Path(config["metadata"])
    with CompactDataset(source, splits) as ds:
        expected_sessions = ds.sessions(ds.ids())

    missing_trial_root = tmp_path / "missing-trial"
    shutil.copytree(source, missing_trial_root)
    file = sorted(missing_trial_root.glob("*.h5"))[0]
    with h5py.File(file, "r+") as h5:
        trial_id = next(key for key in h5 if "phonemes" in h5[key])
        del h5[trial_id]
    with CompactDataset(missing_trial_root, splits) as ds:
        with pytest.raises(ValueError, match="labelled dataset trials differ"):
            pipeline.validate_experiment(
                ds, splits, metadata, "standard", expected_sessions=expected_sessions
            )

    missing_session_root = tmp_path / "missing-session"
    shutil.copytree(source, missing_session_root)
    (missing_session_root / f"{expected_sessions[0]}.h5").unlink()
    with CompactDataset(missing_session_root, splits) as ds:
        with pytest.raises(ValueError, match="input sessions differ"):
            pipeline.validate_experiment(
                ds, splits, metadata, "standard", expected_sessions=expected_sessions
            )


def test_training_rejects_bad_membership(experiment, tmp_path):
    _, config = experiment
    with CompactDataset(config["data"], config["splits"]) as ds:
        ids = ds.ids("train")
        for first, second in (([], ids), (ids, ids), (ids + ids, ds.ids("val"))):
            with pytest.raises(ValueError):
                train(ds, first, second, tmp_path / "out", ModelConfig(), TrainConfig(), {})


def test_compare_rejects_empty_or_duplicate_runs(tmp_path):
    for runs in ([], [Path("a/same"), Path("b/same")]):
        with pytest.raises(ValueError, match="uniquely"):
            pipeline.compare(runs, tmp_path, tmp_path, tmp_path, tmp_path)


def test_cli_dispatch(experiment, tmp_path, monkeypatch, capsys):
    path, _ = experiment
    monkeypatch.setattr(pipeline, "train_plan", lambda *args, **kwargs: {"trained": True})
    pipeline.main(["train", "--config", str(path), "--out", str(tmp_path)])
    assert '"trained": true' in capsys.readouterr().out
    monkeypatch.setattr(pipeline, "compare", lambda *args, **kwargs: {"compared": True})
    pipeline.main(["compare", "--runs", str(tmp_path), "--out", str(tmp_path)])
    assert '"compared": true' in capsys.readouterr().out


def test_interrupted_training_resumes_with_identical_weights(experiment, tmp_path, monkeypatch):
    import importlib

    training = importlib.import_module("paralysis_pipeline.train")
    path, _ = experiment
    pipeline.train_plan(path, tmp_path / "uninterrupted")
    original = training.evaluate
    calls = 0

    def interrupt_second_epoch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError("simulate process interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(training, "evaluate", interrupt_second_epoch)
    with pytest.raises(InterruptedError):
        pipeline.train_plan(path, tmp_path / "resumed")
    monkeypatch.setattr(training, "evaluate", original)
    pipeline.train_plan(path, tmp_path / "resumed", resume=True)
    a = load_checkpoint(tmp_path / "uninterrupted/asg/best.pt")[3]
    b = load_checkpoint(tmp_path / "resumed/asg/best.pt")[3]
    for key, value in a["weights"].items():
        torch.testing.assert_close(value, b["weights"][key], rtol=0, atol=0)
    assert a["epoch"] == b["epoch"]
    # Completed runs are safe to resume without taking more optimizer steps.
    frozen_digest = pipeline.file_digest(tmp_path / "resumed/asg/best.pt")
    pipeline.train_plan(path, tmp_path / "resumed", resume=True)
    assert pipeline.file_digest(tmp_path / "resumed/asg/best.pt") == frozen_digest
    altered = json.loads(path.read_text())
    altered["runs"][0]["training"]["seed"] = 1
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="changed experiment plan"):
        pipeline.train_plan(path, tmp_path / "resumed", resume=True)


def test_independent_workers_cannot_collide_or_select_incomplete_runs(experiment, tmp_path):
    from filelock import FileLock, Timeout

    path, plan = experiment
    first = plan["runs"][0]
    first["training"]["epochs"] = 1
    plan["runs"] = [first, first | {"name": "second"}]
    path.write_text(json.dumps(plan))
    root = tmp_path / "workers"
    root.mkdir()
    (root / "plan.json").write_text(json.dumps(plan))
    for only, resume in ((["unknown"], True), (["asg", "asg"], True), (["asg"], False), ([], True)):
        with pytest.raises(ValueError, match="worker selection"):
            pipeline.train_plan(path, root, only=only, resume=resume)
    with FileLock(str(root / ".asg.training.lock"), timeout=0):
        with pytest.raises(Timeout):
            pipeline.train_plan(path, root, only=["asg"], resume=True)
    first_result = pipeline.train_plan(path, root, only=["asg"], resume=True)
    assert first_result["selection_pending"] is True
    assert not (root / "selection.json").exists()
    with FileLock(str(root / ".asg.training.lock"), timeout=0):
        with pytest.raises(Timeout):
            pipeline.compare(
                [root / "asg"],
                Path(plan["data"]),
                Path(plan["splits"]),
                Path(plan["metadata"]),
                tmp_path / "locked-final",
            )
    with pytest.raises(FileNotFoundError):
        pipeline.compare(
            [root / "asg", root / "second"],
            Path(plan["data"]),
            Path(plan["splits"]),
            Path(plan["metadata"]),
            tmp_path / "partial-final",
        )
    assert not (tmp_path / "partial-final").exists()
    with pytest.raises(FileNotFoundError):
        pipeline.select_plan(path, root)
    pipeline.train_plan(path, root, only=["second"], resume=True)
    selected = pipeline.select_plan(path, root)
    assert selected["selected"] == {"proposed": "asg"}
    saved = json.loads((root / "second/summary.json").read_text())
    saved["val_per"] = -1
    (root / "second/summary.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="summary/checkpoint"):
        pipeline.select_plan(path, root)
    plan["protocol"] = "chronological"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="selection plan"):
        pipeline.select_plan(path, root)


def test_cli_select(experiment, tmp_path, monkeypatch, capsys):
    path, _ = experiment
    monkeypatch.setattr(pipeline, "select_plan", lambda *args: {"selected": True})
    pipeline.main(["select", "--config", str(path), "--out", str(tmp_path)])
    assert '"selected": true' in capsys.readouterr().out


@pytest.mark.parametrize("field", ["best_epoch", "train_ids_sha256", "train_config", "epochs_run"])
def test_selection_and_final_reject_inconsistent_completion(experiment, tmp_path, field):
    path, plan = experiment
    root = tmp_path / "trained"
    pipeline.train_plan(path, root)
    summary_path = root / "asg/summary.json"
    summary = json.loads(summary_path.read_text())
    if field == "train_config":
        summary[field]["seed"] += 1
    elif field == "train_ids_sha256":
        summary[field] = "0" * 64
    else:
        summary[field] += 1
    summary_path.write_text(json.dumps(summary))
    with pytest.raises(ValueError, match="summary/checkpoint"):
        pipeline.select_plan(path, root)
    with pytest.raises(ValueError, match="summary/checkpoint"):
        pipeline.compare(
            [root / "asg"],
            Path(plan["data"]),
            Path(plan["splits"]),
            Path(plan["metadata"]),
            tmp_path / "rejected-final",
        )
    assert not (tmp_path / "rejected-final").exists()


@pytest.mark.integration
def test_final_uses_frozen_validation_selection_and_registered_controls(experiment, tmp_path):
    path, plan = experiment
    control = plan["runs"][0] | {"name": "control"}
    plan["runs"].append(control)
    path.write_text(json.dumps(plan))
    root = tmp_path / "trained"
    pipeline.train_plan(path, root)
    selection = root / "selection.json"
    original = selection.read_bytes()
    final = pipeline.compare(
        [],
        Path(plan["data"]),
        Path(plan["splits"]),
        Path(plan["metadata"]),
        tmp_path / "final",
        selection=selection,
        controls=["control"],
    )
    assert set(final["results"]) == {"asg", "control"}
    assert final["selection_sha256"] == pipeline.file_digest(selection)
    assert selection.read_bytes() == original
    saved = json.loads(original)
    saved["selected"]["proposed"] = "control"  # tied results cannot change the frozen winner
    selection.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="frozen selection"):
        pipeline.compare(
            [],
            Path(plan["data"]),
            Path(plan["splits"]),
            Path(plan["metadata"]),
            tmp_path / "bad-final",
            selection=selection,
        )
    assert not (tmp_path / "bad-final").exists()


def test_selection_locks_workers(experiment, tmp_path):
    from filelock import FileLock, Timeout

    path, _ = experiment
    root = tmp_path / "trained"
    pipeline.train_plan(path, root)
    with FileLock(str(root / ".asg.training.lock"), timeout=0):
        with pytest.raises(Timeout):
            pipeline.select_plan(path, root)


@pytest.mark.parametrize("interruption", ["first_epoch", "best_publish"])
@pytest.mark.parametrize("architecture", ["gru", "tomris-preview"])
def test_resume_recovers_uncommitted_outputs(
    experiment, tmp_path, monkeypatch, interruption, architecture
):
    import importlib

    training = importlib.import_module("paralysis_pipeline.train")
    path, plan = experiment
    plan["runs"][0]["model"]["architecture"] = architecture
    path.write_text(json.dumps(plan))
    pipeline.train_plan(path, tmp_path / "reference")
    original_evaluate, original_save = training.evaluate, training.save_checkpoint
    if interruption == "first_epoch":

        def interrupt(*args, **kwargs):
            raise InterruptedError("killed before first epoch checkpoint")

        monkeypatch.setattr(training, "evaluate", interrupt)
    else:

        def interrupt(destination, payload):
            if destination.name == "best.pt":
                raise InterruptedError("killed while publishing best checkpoint")
            return original_save(destination, payload)

        monkeypatch.setattr(training, "save_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        pipeline.train_plan(path, tmp_path / "interrupted")
    monkeypatch.setattr(training, "evaluate", original_evaluate)
    monkeypatch.setattr(training, "save_checkpoint", original_save)
    pipeline.train_plan(path, tmp_path / "interrupted", resume=True)
    reference = load_checkpoint(tmp_path / "reference/asg/last.pt")[3]
    resumed = load_checkpoint(tmp_path / "interrupted/asg/last.pt")[3]
    for name, value in reference["weights"].items():
        torch.testing.assert_close(value, resumed["weights"][name], rtol=0, atol=0)
    assert reference["epoch"] == resumed["epoch"]


def test_final_rejects_altered_checkpoint_weights_before_test_reads(experiment, tmp_path):
    path, plan = experiment
    root = tmp_path / "trained"
    pipeline.train_plan(path, root)
    best_path = root / "asg/best.pt"
    payload = torch.load(best_path, weights_only=True)
    payload["weights"]["head.bias"][0] += 1
    save_checkpoint(best_path, payload)
    with pytest.raises(ValueError, match="summary/checkpoint"):
        pipeline.compare(
            [root / "asg"],
            Path(plan["data"]),
            Path(plan["splits"]),
            Path(plan["metadata"]),
            tmp_path / "rejected-final",
        )
    assert not (tmp_path / "rejected-final").exists()


def test_recording_sessions_scope_by_acquisition_date(experiment, tmp_path):
    _, config = experiment
    assert pipeline.recording_sessions({"sessions": ["t15.2024.03.08"]}) == ["t15.2024.03.08"]
    plan = {"metadata": config["metadata"], "recording_min_date": "2024-01-01"}
    assert pipeline.recording_sessions(plan) == ["t15.2024.03.08", "t15.2025.03.14"]
    assert pipeline.recording_sessions(plan | {"sessions": ["t15.2025.03.14"]}) == [
        "t15.2025.03.14"
    ]
    with pytest.raises(ValueError, match="violate"):
        pipeline.recording_sessions(plan | {"sessions": ["t15.2023.08.13"]})
    with pytest.raises(ValueError, match="no sessions"):
        pipeline.recording_sessions(plan | {"recording_min_date": "2030-01-01"})
    lines = Path(config["metadata"]).read_text().splitlines()
    shifted = tmp_path / "shifted.csv"
    shifted.write_text("\n".join([lines[0], lines[1].replace("2023-08-13", "2023-08-14")]))
    with pytest.raises(ValueError, match="recording date differs"):
        pipeline.recording_sessions(plan | {"metadata": str(shifted)})
