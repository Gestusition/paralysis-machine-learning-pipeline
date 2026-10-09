"""Synthetic fixtures that mimic the raw Brain-to-Text '25 HDF5 layout."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest

from paralysis_pipeline.data import N_FEATURES

# (block, trial, sentence or None, n_time_steps)
TrialSpec = tuple[int, int, str | None, int]


def write_raw_file(path: Path, session: str, specs: Sequence[TrialSpec], seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        for index, (block, trial, sentence, steps) in enumerate(specs):
            group = file.create_group(f"trial_{index:04d}")
            group.create_dataset(
                "input_features", data=rng.normal(size=(steps, N_FEATURES)).astype(np.float32)
            )
            group.attrs.update(
                {"session": session, "block_num": block, "trial_num": trial, "n_time_steps": steps}
            )
            if sentence is not None:
                n_phonemes = len(sentence.split()) * 3
                ids = np.zeros(500, dtype=np.int32)
                ids[:n_phonemes] = rng.integers(1, 41, size=n_phonemes)
                group.create_dataset("seq_class_ids", data=ids)
                group.create_dataset("transcription", data=np.zeros(500, dtype=np.int32))
                group.attrs.update({"seq_len": n_phonemes, "sentence_label": sentence})
    return path


@pytest.fixture
def raw_root(tmp_path: Path) -> Path:
    """Three sessions (two before 2025, one after) with train, val and test files."""
    root = tmp_path / "raw"
    sessions = ["t15.2023.08.13", "t15.2024.03.08", "t15.2025.03.14"]
    for offset, session in enumerate(sessions):
        base = offset * 100
        train = [
            (block, trial, f"session {offset} block {block} sentence {trial}", 40 + trial)
            for block in (1, 2, 3)
            for trial in range(4)
        ]
        # One val sentence repeats a training sentence and must be excluded from test.
        val = [(9, t, f"held out {offset} {t}", 30) for t in range(3)]
        val.append((9, 3, f"session {offset} block 1 sentence 0", 30))
        write_raw_file(root / session / "data_train.hdf5", session, train, seed=base)
        write_raw_file(root / session / "data_val.hdf5", session, val, seed=base + 1)
        write_raw_file(
            root / session / "data_test.hdf5", session, [(9, 10, None, 25)], seed=base + 2
        )
    return root


@pytest.fixture
def blocks_csv(tmp_path: Path) -> Path:
    path = tmp_path / "blocks.csv"
    lines = ["Date,Post-implant day,Block number,Number of sentences,Corpus,Split"]
    for date, day in (("2023-08-13", 27), ("2024-03-08", 235), ("2025-03-14", 606)):
        lines += [f"{date},{day},{block},4,Switchboard,Train" for block in (1, 2, 3)]
        lines.append(f"{date},{day},9,4,Harvard,Val/Test")
    path.write_text("\n".join(lines) + "\n")
    return path


BASELINE_LOG = """\
2025-06-30 17:24:13,442: Using device: cuda:1
2025-06-30 18:00:00,000: Val batch 2000: PER (avg): 0.3000 CTC Loss (avg): 50.0 time: 7.0
2025-06-30 18:00:00,001: t15.2023.08.13 val PER: 0.3100
2025-06-30 18:00:00,002: Train batch 2200: loss: 1.0 grad norm: 1.0 time: 0.1
2025-06-30 19:00:00,000: Val batch 4000: PER (avg): 0.1000 CTC Loss (avg): 20.0 time: 7.0
2025-06-30 19:00:00,001: t15.2023.08.13 val PER: 0.0900
2025-06-30 19:00:00,002: t15.2023.08.13 test PER: 0.1100
2025-06-30 20:00:00,000: Val batch 6000: PER (avg): 0.1000 CTC Loss (avg): 21.0 time: 7.0
2025-06-30 20:00:00,001: t15.2023.08.13 val PER: 0.0950
"""


@pytest.fixture
def baseline_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "baseline"
    (directory / "checkpoint").mkdir(parents=True)
    (directory / "training_log").write_text(BASELINE_LOG)
    (directory / "checkpoint" / "args.yaml").write_text("model:\n  n_units: 768\n")
    return directory


@pytest.fixture
def make_raw() -> Callable[..., Path]:
    return write_raw_file


@pytest.fixture
def experiment(tmp_path, make_raw, blocks_csv):
    import json

    from paralysis_pipeline import build

    raw = tmp_path / "raw"
    for offset, session in enumerate(("t15.2023.08.13", "t15.2024.03.08", "t15.2025.03.14")):
        specs = [
            (b, t, f"session{offset} block{b} sentence{t}", 100)
            for b in (1, 2, 3)
            for t in range(4)
        ]
        make_raw(raw / session / "data_train.hdf5", session, specs, seed=offset)
        make_raw(
            raw / session / "data_val.hdf5",
            session,
            [(9, t, f"heldout{offset} phrase{t}", 100) for t in range(4)],
            seed=offset + 4,
        )
        make_raw(raw / session / "data_test.hdf5", session, [(10, 0, None, 100)])
    root = tmp_path / "data"
    build.build(raw, root, blocks_csv, mini_sessions=[])
    config = {
        "data": str(root / "full"),
        "splits": str(root / "splits/splits.csv"),
        "metadata": str(root / "metadata/trials.csv"),
        "protocol": "standard",
        "runs": [
            {
                "name": "asg",
                "family": "proposed",
                "model": {"hidden": 8, "layers": 1},
                "training": {
                    "epochs": 2,
                    "threads": 1,
                    "batch_size": 32,
                    "consistency_weight": 0.1,
                },
            }
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    return path, config
