"""Lazy, split-aware access to compact session files for full-dataset training.

:class:`CompactDataset` reads only HDF5 attributes and dataset shapes to build an index
of every trial. Feature and label arrays are read and validated per trial, when a trial
or batch is requested. Memory therefore scales with the active batch and the bounded
file-handle cache, not with the dataset::

    with CompactDataset("datasets/b2t25/full", "datasets/b2t25/splits/splits.csv") as ds:
        train_ids = ds.ids("train")                       # no features read yet
        vocab = SessionVocabulary.from_sessions(ds.sessions(train_ids))
        scaler = SessionStandardizer().fit(ds.iter_trials(train_ids))   # streaming
        for batch in ds.iter_batches(train_ids, 32, vocab, scaler, shuffle=True, seed=0):
            ...

For multiple loader workers, pass the dataset to each worker. Pickling drops open
handles, so every worker opens its own files with its own bounded cache.
"""

from __future__ import annotations

import csv
import random
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py

from paralysis_pipeline import data
from paralysis_pipeline.preprocessing import (
    Batch,
    SessionStandardizer,
    SessionVocabulary,
    make_batch,
)

PROTOCOLS = ("standard", "chronological")


@dataclass(frozen=True)
class TrialInfo:
    """Index entry: where a trial lives and what it is, without its arrays."""

    trial_id: str
    session: str
    block: int
    trial: int
    source_split: str
    path: Path
    n_bins: int
    labelled: bool


class CompactDataset:
    """Index of compact session files with on-demand, validated trial loading."""

    def __init__(
        self,
        directory: Path | str,
        splits_csv: Path | str | None = None,
        sessions: Iterable[str] | None = None,
        max_open_files: int = 4,
    ) -> None:
        if max_open_files < 1:
            raise ValueError("max_open_files must be >= 1")
        self.max_open_files = max_open_files
        self._headers: dict[Path, tuple[str, int, float]] = {}
        self._handles: OrderedDict[Path, h5py.File] = OrderedDict()
        self._index: dict[str, TrialInfo] = {}
        for path in data.compact_files(directory, sessions):
            self._index_file(path)
        self._splits: dict[str, dict[str, str]] = {}
        if splits_csv is not None:
            self._load_splits(Path(splits_csv))

    def _index_file(self, path: Path) -> None:
        with h5py.File(path, "r") as file:
            session, bin_ms, scale = data._compact_header(file, path)
            self._headers[path] = (session, bin_ms, scale)
            for key in file:
                group = file[key]
                where = f"{path}:{key}"
                if not isinstance(group, h5py.Group) or "features" not in group:
                    raise data.DataValidationError(f"{where}: expected a trial group")
                attrs = group.attrs
                block = data._integer_attr(attrs, "block", where, minimum=0)
                trial = data._integer_attr(attrs, "trial", where, minimum=0)
                info = TrialInfo(
                    trial_id=key,
                    session=session,
                    block=block,
                    trial=trial,
                    source_split=data._decode_attr(attrs.get("source_split", "")),
                    path=path,
                    n_bins=int(group["features"].shape[0]),  # shape only, no data read
                    labelled="phonemes" in group,
                )
                if key != f"{session}_b{block:02d}_t{trial:03d}":
                    raise data.DataValidationError(f"{where}: group name does not match trial")
                if key in self._index:
                    raise data.DataValidationError(f"{where}: duplicate trial id {key}")
                self._index[key] = info

    def _load_splits(self, path: Path) -> None:
        with path.open(newline="", encoding="utf-8") as file:
            rows = {row["trial_id"]: row for row in csv.DictReader(file)}
        missing = set(self._index) - set(rows)
        labelled_missing = [t for t in missing if self._index[t].labelled]
        if labelled_missing:
            raise ValueError(f"{len(labelled_missing)} indexed trials are missing from {path}")
        self._splits = {
            protocol: {tid: rows[tid][f"split_{protocol}"] for tid in self._index if tid in rows}
            for protocol in PROTOCOLS
        }

    def __len__(self) -> int:
        return len(self._index)

    def info(self, trial_id: str) -> TrialInfo:
        return self._index[trial_id]

    def ids(
        self,
        split: str | None = None,
        protocol: str = "standard",
        sessions: Iterable[str] | None = None,
    ) -> list[str]:
        """Trial ids in index order, optionally filtered by split and session."""
        if protocol not in PROTOCOLS:
            raise ValueError(f"unknown protocol {protocol!r}")
        if split is not None and not self._splits:
            raise ValueError("pass splits_csv to select trials by split")
        wanted = set(sessions) if sessions is not None else None
        return [
            tid
            for tid, info in self._index.items()
            if (split is None or self._splits[protocol].get(tid) == split)
            and (wanted is None or info.session in wanted)
        ]

    def sessions(self, ids: Iterable[str]) -> list[str]:
        return sorted({self._index[tid].session for tid in ids})

    def _file(self, path: Path) -> h5py.File:
        handle = self._handles.pop(path, None)
        if handle is None:
            handle = h5py.File(path, "r")
            while len(self._handles) >= self.max_open_files:
                _, oldest = self._handles.popitem(last=False)
                oldest.close()
        self._handles[path] = handle
        return handle

    @property
    def open_files(self) -> int:
        return len(self._handles)

    def load(self, trial_id: str) -> data.Trial:
        """Read, validate and dequantise one trial."""
        info = self._index[trial_id]
        session, bin_ms, scale = self._headers[info.path]
        group = self._file(info.path)[trial_id]
        where = f"{info.path}:{trial_id}"
        return data._read_compact_trial(group, trial_id, session, bin_ms, scale, where)

    def iter_trials(self, ids: Iterable[str]) -> Iterator[data.Trial]:
        for trial_id in ids:
            yield self.load(trial_id)

    def iter_batches(
        self,
        ids: Sequence[str],
        batch_size: int,
        vocabulary: SessionVocabulary,
        standardizer: SessionStandardizer | None = None,
        *,
        shuffle: bool = False,
        seed: int | None = None,
        drop_last: bool = False,
    ) -> Iterator[Batch]:
        """Yield padded batches, loading only the trials of the current batch."""
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        order = list(ids)
        if shuffle:
            random.Random(seed).shuffle(order)
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            if drop_last and len(chunk) < batch_size:
                break
            trials = [self.load(tid) for tid in chunk]
            if standardizer is not None:
                trials = standardizer.transform(trials)
            yield make_batch(trials, vocabulary)

    def close(self) -> None:
        while self._handles:
            _, handle = self._handles.popitem()
            handle.close()

    def __enter__(self) -> CompactDataset:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        state["_handles"] = OrderedDict()  # each worker opens its own handles
        return state
