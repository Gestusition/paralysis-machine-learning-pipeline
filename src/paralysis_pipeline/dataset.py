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

``python -m paralysis_pipeline.dataset`` runs this whole workflow on the downloaded data
and prints the process's total peak resident memory after each stage.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from paralysis_pipeline import data
from paralysis_pipeline.preprocessing import (
    Batch,
    SessionStandardizer,
    SessionVocabulary,
    make_batch,
)
from paralysis_pipeline.split import ALLOWED_SPLITS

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
                raw_steps = data._integer_attr(attrs, "n_raw_steps", where, minimum=1)
                features = group["features"]
                expected_bins = -(-raw_steps // (bin_ms // data.RAW_BIN_MS))
                if (
                    not isinstance(features, h5py.Dataset)
                    or features.shape != (expected_bins, data.N_FEATURES)
                    or features.dtype != np.int8
                ):
                    raise data.DataValidationError(f"{where}: invalid compact feature schema")
                source = data._decode_attr(attrs.get("source_split", ""))
                if source not in data.SOURCE_SPLITS:
                    raise data.DataValidationError(f"{where}: unknown source split {source!r}")
                labelled = "phonemes" in group
                if labelled != ("sentence" in attrs) or (not labelled and source != "test"):
                    raise data.DataValidationError(f"{where}: incomplete trial labels")
                if labelled:
                    labels = group["phonemes"]
                    if (
                        not isinstance(labels, h5py.Dataset)
                        or labels.ndim != 1
                        or not labels.shape[0]
                        or not np.issubdtype(labels.dtype, np.integer)
                    ):
                        raise data.DataValidationError(f"{where}: invalid phoneme label schema")
                    data._validate_sentence(attrs["sentence"], where)
                info = TrialInfo(
                    trial_id=key,
                    session=session,
                    block=block,
                    trial=trial,
                    source_split=source,
                    path=path,
                    n_bins=expected_bins,  # shape/attributes only, no arrays read
                    labelled=labelled,
                )
                if key != f"{session}_b{block:02d}_t{trial:03d}":
                    raise data.DataValidationError(f"{where}: group name does not match trial")
                if key in self._index:
                    raise data.DataValidationError(f"{where}: duplicate trial id {key}")
                self._index[key] = info

    def _load_splits(self, path: Path) -> None:
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            required = {"trial_id", *(f"split_{p}" for p in PROTOCOLS)}
            if not required <= set(reader.fieldnames or []):
                raise ValueError(f"{path}: missing required split columns")
            rows = {}
            for row in reader:
                tid = row["trial_id"]
                if not tid or tid in rows:
                    raise ValueError(f"{path}: empty or duplicate trial ID {tid!r}")
                for protocol in PROTOCOLS:
                    if row[f"split_{protocol}"] not in ALLOWED_SPLITS[protocol]:
                        raise ValueError(f"{path}: invalid {protocol} partition for {tid}")
                rows[tid] = row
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
        if split is not None and split not in ALLOWED_SPLITS[protocol]:
            raise ValueError(f"unknown {protocol} partition {split!r}")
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


def peak_rss_bytes() -> int:
    """Peak resident memory of this process so far (whole process, not just features)."""
    if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
        import ctypes
        from ctypes import wintypes

        class _Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        get_process = kernel32.GetCurrentProcess
        get_process.argtypes = []
        get_process.restype = wintypes.HANDLE
        get_memory = psapi.GetProcessMemoryInfo
        get_memory.argtypes = [wintypes.HANDLE, ctypes.POINTER(_Counters), wintypes.DWORD]
        get_memory.restype = wintypes.BOOL
        if not get_memory(get_process(), ctypes.byref(counters), counters.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(counters.PeakWorkingSetSize)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)  # Linux reports KiB


def run_workflow(
    root: Path,
    batch_size: int = 32,
    max_open_files: int = 4,
    epochs: int = 1,
    protocol: str = "standard",
    log: Callable[[str], None] = print,
) -> dict[str, float]:
    """Index -> split selection -> streaming train-only fit -> batched epochs, with RSS."""
    emit = log
    mib = 2**20
    report: dict[str, float] = {"baseline_rss_mib": peak_rss_bytes() / mib}
    start = time.perf_counter()
    with CompactDataset(root / "full", root / "splits" / "splits.csv", None, max_open_files) as ds:
        all_ids = ds.ids()
        feature_gib = sum(ds.info(t).n_bins for t in all_ids) * data.N_FEATURES * 4 / 2**30
        report["index_rss_mib"] = peak_rss_bytes() / mib
        train = ds.ids("train", protocol)
        val, test = ds.ids("val", protocol), ds.ids("test", protocol)
        vocab = SessionVocabulary.from_sessions(ds.sessions(train))
        scaler = SessionStandardizer().fit(ds.iter_trials(train))
        report["fit_rss_mib"] = peak_rss_bytes() / mib
        batches = 0
        largest = 0
        for epoch in range(epochs):
            for batch in ds.iter_batches(
                train, batch_size, vocab, scaler, shuffle=True, seed=epoch
            ):
                batches += 1
                largest = max(largest, batch.features.nbytes)
        report["epoch_rss_mib"] = peak_rss_bytes() / mib
    report.update(
        trials=len(all_ids),
        train=len(train),
        val=len(val),
        test=len(test),
        sessions=len(vocab.sessions),
        all_features_float32_gib=feature_gib,
        batches=batches,
        largest_batch_mib=largest / mib,
        seconds=time.perf_counter() - start,
    )
    emit(
        f"{report['trials']:.0f} trials indexed (all features as float32: "
        f"{feature_gib:.2f} GiB); {protocol} split: train {len(train)}, val {len(val)}, "
        f"test {len(test)}; {len(vocab.sessions)} train sessions"
    )
    emit(
        f"settings: batch_size={batch_size}, workers=0, max_open_files={max_open_files}, "
        f"epochs={epochs}; {batches} batches, largest {largest / mib:.1f} MiB"
    )
    emit(
        "peak RSS (whole process): "
        f"baseline {report['baseline_rss_mib']:.0f} MiB, after index "
        f"{report['index_rss_mib']:.0f} MiB, after train-only fit {report['fit_rss_mib']:.0f}"
        f" MiB, after epochs {report['epoch_rss_mib']:.0f} MiB "
        f"({report['seconds']:.0f} s)"
    )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run and measure the lazy training handoff")
    parser.add_argument("--root", type=Path, default=Path("datasets/b2t25"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-open-files", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="standard")
    args = parser.parse_args(argv)
    run_workflow(args.root, args.batch_size, args.max_open_files, args.epochs, args.protocol)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
