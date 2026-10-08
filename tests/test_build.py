from __future__ import annotations

import csv
from pathlib import Path

import pytest

from paralysis_pipeline import build, data


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@pytest.mark.integration
def test_build_writes_team_dataset_folder(
    raw_root: Path, blocks_csv: Path, baseline_dir: Path, tmp_path: Path, capsys
) -> None:
    out = tmp_path / "b2t25"
    code = build.main(
        [
            "--raw-root", str(raw_root),
            "--out", str(out),
            "--blocks-csv", str(blocks_csv),
            "--baseline-dir", str(baseline_dir),
            "--mini-sessions", "t15.2023.08.13",
        ]
    )  # fmt: skip
    assert code == 0
    assert "'trials': 48" in capsys.readouterr().out

    assert sorted(p.name for p in (out / "full").iterdir()) == [
        "t15.2023.08.13.h5",
        "t15.2024.03.08.h5",
        "t15.2025.03.14.h5",
    ]
    native = data.load_compact(out / "native_20ms")
    assert len(native) == 12 and {t.source_split for t in native} == {"val"}
    assert native[0].bin_ms == 20
    assert [p.name for p in (out / "mini").iterdir()] == ["t15.2023.08.13.h5"]
    mini = data.load_compact(out / "mini")
    assert len(mini) == 16 and mini[0].bin_ms == 80

    trials = _read(out / "metadata" / "trials.csv")
    assert len(trials) == 48
    row = next(r for r in trials if r["trial_id"] == "t15.2023.08.13_b09_t000")
    assert row["corpus"] == "Harvard"
    assert row["post_implant_day"] == "27"
    assert row["source_split"] == "val"
    assert len(row["phonemes"].split()) == int(row["n_phonemes"])

    assert int(row["n_bins"]) == -(-int(row["n_raw_steps"]) // 4)
    assert int(row["ctc_min_bins"]) >= int(row["n_phonemes"])
    assert row["clipped_values"] == "0"
    assert float(row["max_quant_error"]) <= 0.05
    report = _read(out / "metadata" / "compaction_report.csv")
    assert [r["session"] for r in report] == ["t15.2023.08.13", "t15.2024.03.08", "t15.2025.03.14"]
    assert report[0]["bin_ms"] == "80" and report[0]["n_trials"] == "16"
    assert int(report[0]["max_feasible_stride"]) >= int(float(report[0]["min_bins_per_ctc_frame"]))
    assert 0 <= int(report[0]["infeasible_at_stride_2"]) <= int(report[0]["infeasible_at_stride_4"])

    sessions = _read(out / "metadata" / "sessions.csv")
    assert [s["n_test_unlabelled"] for s in sessions] == ["1", "1", "1"]
    assert sessions[0]["n_train"] == "12" and sessions[0]["n_val"] == "4"
    assert sessions[0]["corpora"] == "Harvard;Switchboard"

    splits = _read(out / "splits" / "splits.csv")
    assert {r["trial_id"] for r in splits} == {r["trial_id"] for r in trials}
    assert len(_read(out / "metadata" / "feature_layout.csv")) == data.N_FEATURES
    assert len(_read(out / "metadata" / "phonemes.csv")) == data.N_CLASSES
    assert (out / "metadata" / "blocks.csv").read_text() == blocks_csv.read_text()
    baseline = _read(out / "metadata" / "baseline_per_session.csv")
    assert baseline[0]["best_val_batch"] == "4000"
    assert (out / "baseline" / "args.yaml").exists()


def test_build_without_baseline_and_blocks_in_place(raw_root: Path, blocks_csv: Path, tmp_path):
    out = tmp_path / "b2t25"
    in_place = out / "metadata" / "blocks.csv"
    in_place.parent.mkdir(parents=True)
    in_place.write_text(blocks_csv.read_text())
    (raw_root / "t15.2024.03.08" / "data_val.hdf5").unlink()  # train-only session
    summary = build.build(raw_root, out, in_place, mini_sessions=[])
    assert summary["trials"] == 44
    assert summary["test"] == 6
    assert len(list((out / "native_20ms").iterdir())) == 2
    assert not (out / "metadata" / "baseline_per_session.csv").exists()
