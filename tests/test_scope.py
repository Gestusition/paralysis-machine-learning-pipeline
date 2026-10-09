import json
from pathlib import Path

import pytest

from paralysis_pipeline import pipeline
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.model import ModelConfig
from paralysis_pipeline.scope import build_scope, main


def test_name_and_legacy_checkpoint_identity():
    assert ModelConfig().display_name == "Tomris-Preview"
    assert ModelConfig(architecture="asg").display_name == "ASG-CTC (legacy)"
    assert ModelConfig(architecture="gru").display_name == "GRU-CTC"


@pytest.mark.integration
def test_date_scope_train_and_final_never_use_older_neural_trials(
    experiment, tmp_path, monkeypatch
):
    path, plan = experiment
    metadata = Path(plan["metadata"])
    original = metadata.read_bytes()
    report = build_scope(metadata, tmp_path / "scope")
    assert report["sessions"] == ["t15.2025.03.14"]
    assert metadata.read_bytes() == original
    plan |= {"recording_min_date": "2025-01-01", "splits": str(tmp_path / "scope/splits.csv")}
    path.write_text(json.dumps(plan))
    seen = []
    load = CompactDataset.load

    def recording(self, tid):
        seen.append(tid)
        return load(self, tid)

    monkeypatch.setattr(CompactDataset, "load", recording)
    result = pipeline.train_plan(path, tmp_path / "run")
    assert result["runs"]["asg"]["model_name"] == "Tomris-Preview"
    assert seen and all(t.startswith("t15.2025.") for t in seen)
    final = pipeline.compare(
        [tmp_path / "run/asg"],
        Path(plan["data"]),
        Path(plan["splits"]),
        metadata,
        tmp_path / "final",
    )
    assert all(t.startswith("t15.2025.") for t in final["test_ids"])
    assert (
        final["results"]["asg"]["provenance"]["recording_policy"]["first_recording"] >= "2025-01-01"
    )
    with pytest.raises(ValueError, match="before recording_min_date"):
        pipeline.compare(
            [tmp_path / "run/asg"],
            Path(plan["data"]),
            Path(plan["splits"]),
            metadata,
            tmp_path / "bad-final",
            sessions=["t15.2023.08.13"],
        )
    assert not (tmp_path / "bad-final").exists()


def test_recording_policy_rejects_dates_not_release_years(experiment):
    _, plan = experiment
    plan["recording_min_date"] = "2025-01-01"
    plan["sessions"] = ["t15.2023.08.13"]
    with pytest.raises(ValueError, match="violate"):
        pipeline.recording_sessions(plan)
    plan.pop("sessions")
    plan["recording_min_date"] = "2026-01-01"
    with pytest.raises(ValueError, match="no sessions"):
        pipeline.recording_sessions(plan)
    plan["recording_min_date"] = "2025-01-01"
    metadata = Path(plan["metadata"])
    text = metadata.read_text()
    metadata.write_text(text.replace("2023-08-13", "2025-08-13"))
    with pytest.raises(ValueError, match="differs"):
        pipeline.recording_sessions(plan)


def test_scope_validation_and_cli(experiment, tmp_path, capsys):
    _, plan = experiment
    meta = Path(plan["metadata"])
    for minimum in ("not-a-date", "2026-01-01"):
        with pytest.raises(ValueError):
            build_scope(meta, tmp_path / "bad", minimum)
    main(["--metadata", str(meta), "--out", str(tmp_path / "good")])
    assert '"recording_min_date": "2025-01-01"' in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        build_scope(meta, tmp_path / "good")
    meta.write_text(meta.read_text().replace("2023-08-13", "2025-08-13"))
    with pytest.raises(ValueError, match="differs"):
        build_scope(meta, tmp_path / "bad")


def test_recording_subset_is_optional_experiment_design_not_release_eligibility(
    experiment, tmp_path
):
    _, plan = experiment
    report = build_scope(Path(plan["metadata"]), tmp_path / "older", minimum="2024-01-01")
    assert report["sessions"] == ["t15.2024.03.08", "t15.2025.03.14"]
