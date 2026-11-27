"""Synthetic fixtures: raw per-trial HDF5 sessions and their compact 80 ms form."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat

from paralysis_pipeline import data, split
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


def build_compact(raw_root: Path, out: Path) -> Path:
    """Write a synthetic compact dataset (80 ms int8 files, trial metadata and splits)."""
    rows, refs = [], []
    for session, trials in data.iter_raw_sessions(raw_root, ["train", "val"]):
        data.write_compact_session(trials, out / "full" / f"{session}.h5", bin_factor=4, scale=10.0)
        for trial in trials:
            rows.append(
                {
                    "trial_id": trial.trial_id,
                    "session": trial.session,
                    "date": data.session_date(trial.session).isoformat(),
                    "block": trial.block,
                    "source_split": trial.source_split,
                    "sentence": trial.sentence,
                }
            )
            refs.append(split.TrialRef.from_trial(trial))
    _write_csv(out / "metadata" / "trials.csv", rows)
    _write_csv(out / "splits" / "splits.csv", split.split_table(refs))
    return out


def _write_csv(path: Path, rows: Sequence[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def built(raw_root: Path, tmp_path: Path) -> Path:
    """The ``raw_root`` sessions in compact form."""
    return build_compact(raw_root, tmp_path / "compact")


@pytest.fixture
def make_raw() -> Callable[..., Path]:
    return write_raw_file


@pytest.fixture
def experiment(tmp_path, make_raw):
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
    root = build_compact(raw, tmp_path / "data")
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


@pytest.fixture
def voice_source(tmp_path):
    """A tiny five-day 2026-style MATLAB archive and its pinned size/SHA-256 manifest."""
    archive = tmp_path / "source.zip"
    # Distinct canonical cues permit a genuine whole-session holdout.
    sentences = ["hello there", "i am ready", "we go now", "you see me", "they are here"]
    with zipfile.ZipFile(archive, "w") as bundle:
        for day, sentence in zip((25, 34, 81, 193, 195), sentences, strict=True):
            power, crossings, cues = (np.empty((2, 1), dtype=object) for _ in range(3))
            for index in range(2):
                power[index, 0] = np.full((160, 256), 0.123 + index, dtype=np.float32)
                crossings[index, 0] = np.full((160, 256), -0.246 - index, dtype=np.float32)
                cues[index, 0] = sentence
            buffer = io.BytesIO()
            savemat(
                buffer,
                {
                    "spikepow_trials": power,
                    "threshcross_trials": crossings,
                    "cues": cues,
                    "participant": "T15",
                    "session": f"t15_day{day:03d}",
                    "neural_bin_size_ms": 10,
                    "trial_description": "copy task",
                },
            )
            bundle.writestr(
                f"t15_neural_data/t15_day{day:03d}/t15_day{day:03d}_neural_data.mat",
                buffer.getvalue(),
            )
        bundle.writestr("brain2voice_pretrained.h5", b"must never be imported")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "t15-voice2026",
                "version": "voice2026-v1",
                "publication_date": "2026-05-08",
                "source_bin_ms": 10,
                "asset": {
                    "size": archive.stat().st_size,
                    "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                },
            }
        )
    )
    return archive, manifest
