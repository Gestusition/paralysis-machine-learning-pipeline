"""Lazy controlled views of the *same* original float trials for compaction studies.

No float signal is reconstructed from int8. All three views start from the validated
Dryad 20 ms floats. The pinned existing trial splits and preprocessing still apply.
"""

from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np

from paralysis_pipeline import data
from paralysis_pipeline.dataset import CompactDataset, TrialInfo

REPRESENTATIONS = ("compact80", "float20", "int8_20", "int8_80")
VOICE_REPRESENTATIONS = (
    "voice2026-float20",
    "voice2026-float80",
    "voice2026-int8_20",
    "voice2026-int8_80",
)


class RawDataset(CompactDataset):
    """Reuse split-aware batching and bounded HDF5 handles, reading one raw group at a time."""

    def __init__(self, directory, splits_csv, representation, sessions=None, max_open_files=4):
        if representation not in REPRESENTATIONS[1:] or max_open_files < 1:
            raise ValueError("invalid raw representation or file cache size")
        self.representation = representation
        self.bin_ms = 80 if representation == "int8_80" else 20
        self.max_open_files = max_open_files
        self._handles = OrderedDict()
        self._index = {}
        self._groups = {}
        wanted = set(sessions) if sessions is not None else None
        for path in data.raw_files(directory):
            if wanted is not None and path.parent.name not in wanted:
                continue
            source = path.stem.removeprefix("data_")
            with h5py.File(path, "r") as file:
                for key in file:
                    group = file[key]
                    where = f"{path}:{key}"
                    if not isinstance(group, h5py.Group) or "input_features" not in group:
                        raise data.DataValidationError(f"{where}: expected raw trial group")
                    session = data._decode_attr(group.attrs.get("session", ""))
                    data.session_date(session)
                    if session != path.parent.name:
                        raise data.DataValidationError(f"{where}: session differs from directory")
                    block = data._integer_attr(group.attrs, "block_num", where, minimum=0)
                    trial = data._integer_attr(group.attrs, "trial_num", where, minimum=0)
                    steps = data._integer_attr(group.attrs, "n_time_steps", where, minimum=1)
                    shape = group["input_features"].shape
                    if shape != (steps, data.N_FEATURES):
                        raise data.DataValidationError(f"{where}: invalid feature shape")
                    tid = f"{session}_b{block:02d}_t{trial:03d}"
                    if tid in self._index:
                        raise data.DataValidationError(f"{where}: duplicate trial ID")
                    self._index[tid] = TrialInfo(
                        tid,
                        session,
                        block,
                        trial,
                        source,
                        path,
                        -(-steps // (self.bin_ms // 20)),
                        True,
                    )
                    # Small identifiers only; never cache the features or targets.
                    self._groups[tid] = key
        if not self._index:
            raise ValueError("no trials in selected raw sessions")
        self._load_splits(Path(splits_csv))

    def load(self, trial_id):
        info = self.info(trial_id)
        group = self._file(info.path)[self._groups[trial_id]]
        where = f"{info.path}:{group.name}"
        features = np.asarray(group["input_features"][:], dtype=np.float32)
        data._validate_features(features, where)
        labels, sentence = data._read_raw_labels(group, where, info.source_split)
        raw_steps = features.shape[0]
        if self.representation == "int8_80":
            features = data.downsample(features, 4)
        if self.representation != "float20":
            features = data.dequantize(data.quantize(features, 10.0), 10.0)
        return data.Trial(
            info.session,
            info.block,
            info.trial,
            info.source_split,
            features,
            self.bin_ms,
            labels,
            sentence,
            raw_steps,
        )


def open_dataset(directory, splits_csv, representation="compact80", sessions=None):
    if representation in VOICE_REPRESENTATIONS:
        from paralysis_pipeline.voice import VoiceDataset

        return VoiceDataset(directory, splits_csv, representation, sessions)
    if representation not in REPRESENTATIONS:
        raise ValueError(f"representation must be one of {REPRESENTATIONS}")
    if representation == "compact80":
        return CompactDataset(directory, splits_csv, sessions=sessions)
    return RawDataset(directory, splits_csv, representation, sessions)
