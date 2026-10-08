"""Loading, validation and compaction of the Brain-to-Text '25 (T15) neural dataset.

The raw Dryad release stores one HDF5 file per session and source split
(``<session>/data_{train,val,test}.hdf5``) with 20 ms bins of 512 features. The compact
format written here keeps every labelled trial but averages ``bin_factor`` raw bins and
stores features as int8 (``round(value * scale)``), which makes the full labelled
dataset small enough to distribute through a GitHub release.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import h5py
import numpy as np

PHONEMES: tuple[str, ...] = (
    "BLANK",
    "AA", "AE", "AH", "AO", "AW", "AY", "B", "CH", "D", "DH",
    "EH", "ER", "EY", "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P", "R", "S", "SH",
    "T", "TH", "UH", "UW", "V", "W", "Y", "Z", "ZH",
    "|",
)  # fmt: skip
"""CTC class index -> ARPAbet phoneme. 0 is the CTC blank, 40 the word boundary."""

BLANK_ID = 0
WORD_BOUNDARY_ID = len(PHONEMES) - 1
N_CLASSES = len(PHONEMES)

N_ELECTRODES = 256
N_FEATURES = 2 * N_ELECTRODES
RAW_BIN_MS = 20
ARRAYS: tuple[str, ...] = ("ventral_6v", "area_4", "area_55b", "dorsal_6v")
FEATURE_TYPES: tuple[str, ...] = ("threshold_crossings", "spike_band_power")
IMPLANT_DATE = date(2023, 7, 17)
"""Session 2023-08-11 is post-implant day 25 in the dataset description."""

SOURCE_SPLITS: tuple[str, ...] = ("train", "val", "test")
COMPACT_FORMAT_VERSION = 1
_SESSION_RE = re.compile(r"^t15\.(\d{4})\.(\d{2})\.(\d{2})$")


class DataValidationError(ValueError):
    """Raised when a file or trial does not match the expected dataset schema."""


@dataclass(frozen=True)
class Trial:
    """One attempted sentence: neural features plus labels when available."""

    session: str
    block: int
    trial: int
    source_split: str
    features: np.ndarray
    """(time bins, 512) float32 features."""
    bin_ms: int = RAW_BIN_MS
    phonemes: np.ndarray | None = None
    """Phoneme class ids (1..40) without padding, or None for unlabelled trials."""
    sentence: str | None = None
    n_raw_steps: int | None = None

    @property
    def trial_id(self) -> str:
        return f"{self.session}_b{self.block:02d}_t{self.trial:03d}"

    @property
    def is_labelled(self) -> bool:
        return self.phonemes is not None


def feature_layout() -> list[dict[str, object]]:
    """Describe each of the 512 feature columns.

    Columns 0-255 are threshold crossings and 256-511 spike band power; each half is
    ordered ventral 6v, area 4, 55b, dorsal 6v with 64 electrodes per array.
    """
    rows: list[dict[str, object]] = []
    per_array = N_ELECTRODES // len(ARRAYS)
    for index in range(N_FEATURES):
        type_index, electrode = divmod(index, N_ELECTRODES)
        rows.append(
            {
                "feature_index": index,
                "feature_type": FEATURE_TYPES[type_index],
                "array": ARRAYS[electrode // per_array],
                "electrode": electrode,
                "array_channel": electrode % per_array,
            }
        )
    return rows


def session_date(session: str) -> date:
    """Return the recording date encoded in a session name such as ``t15.2023.08.13``."""
    match = _SESSION_RE.match(session)
    if match is None:
        raise DataValidationError(f"invalid session name: {session!r}")
    year, month, day = (int(part) for part in match.groups())
    return date(year, month, day)


def post_implant_day(session: str) -> int:
    return (session_date(session) - IMPLANT_DATE).days


def phonemes_to_text(ids: Iterable[int]) -> str:
    return " ".join(PHONEMES[int(i)] for i in ids)


def _decode_attr(value: object) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def _validate_features(features: np.ndarray, where: str) -> None:
    if features.ndim != 2 or features.shape[1] != N_FEATURES:
        raise DataValidationError(f"{where}: expected (T, {N_FEATURES}), got {features.shape}")
    if features.shape[0] == 0:
        raise DataValidationError(f"{where}: empty trial")
    if not np.isfinite(features).all():
        raise DataValidationError(f"{where}: non-finite feature values")


def _integer_attr(attrs: h5py.AttributeManager, name: str, where: str, minimum: int) -> int:
    if name not in attrs:
        raise DataValidationError(f"{where}: missing attribute {name!r}")
    value = attrs[name]
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise DataValidationError(f"{where}: attribute {name!r} must be an integer, got {value!r}")
    if value < minimum:
        raise DataValidationError(f"{where}: attribute {name!r} must be >= {minimum}, got {value}")
    return int(value)


def _check_integer_vector(values: np.ndarray, where: str) -> None:
    if values.ndim != 1:
        raise DataValidationError(f"{where}: phoneme labels must be 1-D, got {values.shape}")
    if not np.issubdtype(values.dtype, np.integer):
        raise DataValidationError(f"{where}: phoneme labels must be integers, got {values.dtype}")


def _validate_label_array(values: np.ndarray, where: str) -> np.ndarray:
    """Check shape, dtype and range of an unpadded label array before narrowing it."""
    _check_integer_vector(values, where)
    if values.size == 0:
        raise DataValidationError(f"{where}: empty phoneme label")
    if values.min() < 1 or values.max() > WORD_BOUNDARY_ID:
        raise DataValidationError(f"{where}: phoneme ids outside 1..{WORD_BOUNDARY_ID}")
    return values.astype(np.uint8)


def _validate_sentence(value: object, where: str) -> str:
    sentence = _decode_attr(value).strip()
    if not sentence:
        raise DataValidationError(f"{where}: empty sentence label")
    return sentence


def _read_raw_labels(
    group: h5py.Group, where: str, source_split: str
) -> tuple[np.ndarray | None, str | None]:
    attrs = group.attrs
    label_fields = {"seq_class_ids" in group, "seq_len" in attrs, "sentence_label" in attrs}
    if label_fields == {False}:
        if source_split != "test":
            raise DataValidationError(f"{where}: {source_split} trial without labels")
        return None, None
    if label_fields != {True}:
        raise DataValidationError(
            f"{where}: seq_class_ids, seq_len and sentence_label must all be present"
        )
    padded = group["seq_class_ids"][()]
    _check_integer_vector(padded, where)
    seq_len = _integer_attr(attrs, "seq_len", where, minimum=1)
    if seq_len > padded.shape[0]:
        raise DataValidationError(f"{where}: seq_len {seq_len} exceeds {padded.shape[0]} labels")
    if np.any(padded[seq_len:] != 0):
        raise DataValidationError(f"{where}: non-zero labels after seq_len (padding must be 0)")
    phonemes = _validate_label_array(padded[:seq_len], where)
    return phonemes, _validate_sentence(attrs["sentence_label"], where)


def read_raw_file(path: Path | str, source_split: str | None = None) -> list[Trial]:
    """Read and validate one raw ``data_<split>.hdf5`` file."""
    path = Path(path)
    if source_split is None:
        source_split = path.stem.removeprefix("data_")
    if source_split not in SOURCE_SPLITS:
        raise DataValidationError(f"{path}: unknown source split {source_split!r}")

    trials: list[Trial] = []
    with h5py.File(path, "r") as file:
        for key in file:
            group = file[key]
            where = f"{path}:{key}"
            attrs = group.attrs
            if "session" not in attrs:
                raise DataValidationError(f"{where}: missing attribute 'session'")
            block = _integer_attr(attrs, "block_num", where, minimum=0)
            trial = _integer_attr(attrs, "trial_num", where, minimum=0)
            n_steps = _integer_attr(attrs, "n_time_steps", where, minimum=1)
            if "input_features" not in group:
                raise DataValidationError(f"{where}: missing input_features")
            features = np.asarray(group["input_features"][:], dtype=np.float32)
            _validate_features(features, where)
            if n_steps != features.shape[0]:
                raise DataValidationError(f"{where}: n_time_steps does not match features")
            session = _decode_attr(attrs["session"])
            session_date(session)
            phonemes, sentence = _read_raw_labels(group, where, source_split)

            trials.append(
                Trial(
                    session=session,
                    block=block,
                    trial=trial,
                    source_split=source_split,
                    features=features,
                    phonemes=phonemes,
                    sentence=sentence,
                    n_raw_steps=features.shape[0],
                )
            )
    return trials


def raw_files(root: Path | str, splits: Iterable[str] = ("train", "val")) -> list[Path]:
    """List raw HDF5 files below ``root`` for the given source splits, sorted by session."""
    root = Path(root)
    wanted = set(splits)
    files = [
        path
        for path in sorted(root.glob("t15.*/data_*.hdf5"))
        if not path.name.startswith("._") and path.stem.removeprefix("data_") in wanted
    ]
    if not files:
        raise FileNotFoundError(f"no raw data_<split>.hdf5 files found under {root}")
    return files


def downsample(features: np.ndarray, factor: int) -> np.ndarray:
    """Average non-overlapping groups of ``factor`` bins; a shorter final group is kept."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    if factor == 1:
        return features.astype(np.float32, copy=False)
    n_steps = features.shape[0]
    n_bins = -(-n_steps // factor)
    padded = np.zeros((n_bins * factor, features.shape[1]), dtype=np.float64)
    padded[:n_steps] = features
    counts = np.full(n_bins, factor, dtype=np.float64)
    counts[-1] = n_steps - (n_bins - 1) * factor
    sums = padded.reshape(n_bins, factor, -1).sum(axis=1)
    return (sums / counts[:, None]).astype(np.float32)


def quantize(features: np.ndarray, scale: float) -> np.ndarray:
    return np.clip(np.rint(features * scale), -127, 127).astype(np.int8)


def dequantize(values: np.ndarray, scale: float) -> np.ndarray:
    return values.astype(np.float32) / np.float32(scale)


def ctc_min_frames(labels: Iterable[int]) -> int:
    """Fewest output frames a CTC alignment needs: one per label plus a blank per repeat."""
    ids = [int(i) for i in labels]
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:], strict=False))


def max_ctc_stride(n_bins: int, min_frames: int) -> int:
    """Largest time stride ``s`` with ``ceil(n_bins / s) >= min_frames`` (0 if none)."""
    if min_frames > n_bins:
        return 0
    if min_frames <= 1:
        return n_bins
    return -(-n_bins // (min_frames - 1)) - 1


def compaction_error(features: np.ndarray, bin_factor: int, scale: float) -> tuple[int, float]:
    """Return ``(clipped values, max quantisation error of unclipped values)``.

    Errors are measured against the time-averaged float features, so they isolate int8
    quantisation and clipping from the separate change in temporal resolution.
    """
    averaged = downsample(features, bin_factor)
    scaled = np.rint(averaged * scale)
    clipped = np.abs(scaled) > 127
    restored = dequantize(quantize(averaged, scale), scale)
    error = np.abs(restored - averaged)[~clipped]
    return int(clipped.sum()), float(error.max()) if error.size else 0.0


def write_compact_session(
    trials: list[Trial], path: Path | str, *, bin_factor: int, scale: float
) -> None:
    """Write one session's raw trials to the compact int8 format."""
    if not trials:
        raise ValueError("no trials to write")
    sessions = {trial.session for trial in trials}
    if len(sessions) != 1:
        raise ValueError(f"expected one session, got {sorted(sessions)}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as file:
        file.attrs.update(
            {
                "format_version": COMPACT_FORMAT_VERSION,
                "session": trials[0].session,
                "bin_ms": trials[0].bin_ms * bin_factor,
                "scale": scale,
            }
        )
        for trial in trials:
            if trial.trial_id in file:
                raise DataValidationError(f"duplicate trial id {trial.trial_id}")
            group = file.create_group(trial.trial_id)
            group.create_dataset(
                "features",
                data=quantize(downsample(trial.features, bin_factor), scale),
                compression="gzip",
                compression_opts=6,
                shuffle=True,
            )
            group.attrs.update(
                {
                    "block": trial.block,
                    "trial": trial.trial,
                    "source_split": trial.source_split,
                    "n_raw_steps": trial.n_raw_steps or trial.features.shape[0],
                }
            )
            if trial.phonemes is not None:
                group.create_dataset("phonemes", data=trial.phonemes.astype(np.uint8))
                group.attrs["sentence"] = trial.sentence or ""


def _compact_header(file: h5py.File, path: Path) -> tuple[str, int, float]:
    where = str(path)
    for name in ("format_version", "session", "bin_ms", "scale"):
        if name not in file.attrs:
            raise DataValidationError(f"{where}: missing file attribute {name!r}")
    version = _integer_attr(file.attrs, "format_version", where, minimum=0)
    if version != COMPACT_FORMAT_VERSION:
        raise DataValidationError(f"{where}: unsupported compact format version {version}")
    session = _decode_attr(file.attrs["session"])
    session_date(session)
    bin_ms = _integer_attr(file.attrs, "bin_ms", where, minimum=RAW_BIN_MS)
    if bin_ms % RAW_BIN_MS:
        raise DataValidationError(f"{where}: bin_ms {bin_ms} is not a multiple of {RAW_BIN_MS}")
    scale = file.attrs["scale"]
    if isinstance(scale, bool | np.bool_) or not isinstance(scale, int | float | np.number):
        raise DataValidationError(f"{where}: scale must be a number, got {scale!r}")
    if not np.isfinite(scale) or scale <= 0:
        raise DataValidationError(f"{where}: scale must be positive and finite, got {scale}")
    return session, bin_ms, float(scale)


def _read_compact_trial(
    group: object, key: str, session: str, bin_ms: int, scale: float, where: str
) -> Trial:
    if not isinstance(group, h5py.Group):
        raise DataValidationError(f"{where}: expected a trial group")
    attrs = group.attrs
    block = _integer_attr(attrs, "block", where, minimum=0)
    trial = _integer_attr(attrs, "trial", where, minimum=0)
    n_raw_steps = _integer_attr(attrs, "n_raw_steps", where, minimum=1)
    if "source_split" not in attrs:
        raise DataValidationError(f"{where}: missing attribute 'source_split'")
    source_split = _decode_attr(attrs["source_split"])
    if source_split not in SOURCE_SPLITS:
        raise DataValidationError(f"{where}: unknown source split {source_split!r}")
    expected_key = f"{session}_b{block:02d}_t{trial:03d}"
    if key != expected_key:
        raise DataValidationError(f"{where}: group name does not match {expected_key}")

    if "features" not in group:
        raise DataValidationError(f"{where}: missing features")
    stored = group["features"][()]
    if stored.dtype != np.int8:
        raise DataValidationError(f"{where}: features must be int8, got {stored.dtype}")
    features = dequantize(stored, scale)
    _validate_features(features, where)
    expected_bins = -(-n_raw_steps // (bin_ms // RAW_BIN_MS))
    if features.shape[0] != expected_bins:
        raise DataValidationError(
            f"{where}: {features.shape[0]} bins, expected {expected_bins} from n_raw_steps"
        )

    if ("phonemes" in group) != ("sentence" in attrs):
        raise DataValidationError(f"{where}: phonemes and sentence must be stored together")
    phonemes = sentence = None
    if "phonemes" in group:
        phonemes = _validate_label_array(group["phonemes"][()], where)
        sentence = _validate_sentence(attrs["sentence"], where)
    elif source_split != "test":
        raise DataValidationError(f"{where}: {source_split} trial without labels")
    return Trial(
        session=session,
        block=block,
        trial=trial,
        source_split=source_split,
        features=features,
        bin_ms=bin_ms,
        phonemes=phonemes,
        sentence=sentence,
        n_raw_steps=n_raw_steps,
    )


def read_compact_session(path: Path | str) -> list[Trial]:
    """Read and validate a compact session file into float32 :class:`Trial` objects."""
    path = Path(path)
    with h5py.File(path, "r") as file:
        session, bin_ms, scale = _compact_header(file, path)
        return [
            _read_compact_trial(file[key], key, session, bin_ms, scale, f"{path}:{key}")
            for key in file
        ]


def compact_files(directory: Path | str, sessions: Iterable[str] | None = None) -> list[Path]:
    directory = Path(directory)
    files = sorted(p for p in directory.glob("t15.*.h5") if not p.name.startswith("._"))
    if sessions is not None:
        wanted = set(sessions)
        files = [p for p in files if p.stem in wanted]
    if not files:
        raise FileNotFoundError(f"no compact t15.*.h5 session files found in {directory}")
    return files


def load_compact(directory: Path | str, sessions: Iterable[str] | None = None) -> list[Trial]:
    """Load compact session files (e.g. ``datasets/b2t25/mini`` or the full release)."""
    return [
        trial for path in compact_files(directory, sessions) for trial in read_compact_session(path)
    ]


def iter_raw_sessions(
    root: Path | str, splits: Iterable[str] = ("train", "val")
) -> Iterator[tuple[str, list[Trial]]]:
    """Yield ``(session, trials)`` for each raw session, merging the requested splits."""
    by_session: dict[str, list[Path]] = {}
    for path in raw_files(root, splits):
        by_session.setdefault(path.parent.name, []).append(path)
    for session, paths in by_session.items():
        trials = [trial for path in paths for trial in read_raw_file(path)]
        mismatched = {t.session for t in trials} - {session}
        if mismatched:
            raise DataValidationError(f"{session}: trials labelled with {sorted(mismatched)}")
        yield session, trials
