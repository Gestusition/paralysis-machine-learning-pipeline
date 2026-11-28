"""Prepare the 2026 T15 neural release for fresh phoneme-CTC experiments.

Only neural MATLAB files are imported; published pretrained voice models and LPCNet
targets are never loaded. Phoneme references are deterministic CMUdict pronunciations
of sentence cues, not measurements of the participant's acoustic realizations.
"""

import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from collections import Counter, OrderedDict
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path, PurePosixPath

import cmudict
import h5py
import numpy as np
from scipy.io import loadmat

from paralysis_pipeline import data, split
from paralysis_pipeline.dataset import CompactDataset, TrialInfo

VIEWS = {
    "voice2026-float20": (20, False),
    "voice2026-float80": (80, False),
    "voice2026-int8_20": (20, True),
    "voice2026-int8_80": (80, True),
}
_DAY_FILE = re.compile(r"^t15_day(\d+)_neural_data\.mat$")


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def cue_targets(cue: str, lexicon: dict) -> np.ndarray:
    words = split.normalize_sentence(cue).split()
    if not words:
        raise data.DataValidationError("empty sentence cue")
    classes = {p: i for i, p in enumerate(data.PHONEMES)}
    targets = []
    for word in words:
        if word not in lexicon:
            raise data.DataValidationError(
                f"word absent from fixed pronunciation lexicon: {word!r}"
            )
        pronunciation = lexicon[word][0]
        if not pronunciation:
            raise data.DataValidationError(f"empty pronunciation: {word!r}")
        for phone in pronunciation:
            phone = phone.rstrip("012")
            if phone not in classes or phone in ("BLANK", "|"):
                raise data.DataValidationError(f"invalid pronunciation phoneme: {phone!r}")
            targets.append(classes[phone])
        targets.append(data.WORD_BOUNDARY_ID)
    return np.array(targets, dtype=np.uint8)


def _cells(value: np.ndarray, name: str) -> list:
    if value.ndim > 2 or (value.ndim == 2 and min(value.shape) != 1):
        raise data.DataValidationError(f"{name}: expected a MATLAB trial vector")
    return list(value.ravel(order="F"))


def canonical_cue(cue: str, aliases: dict) -> str:
    # Preserve source text separately; freeze lexical label rules before fitting.
    for character in ("\u2019", "\u2018", "\x92", "\ufffd"):
        cue = cue.replace(character, "'")
    return " ".join(aliases.get(w, w) for w in split.normalize_sentence(cue).split())


def _text(value) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, np.ndarray) and value.dtype.kind in ("U", "S"):
        return "".join(str(v) for v in value.ravel()).strip()
    raise data.DataValidationError("cue must be a MATLAB string")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def prepare(
    archive: Path,
    out: Path,
    manifest: Path,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    overrides: Path | None = None,
) -> dict:
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if date.fromisoformat(source["publication_date"]).year != 2026 or source["source_bin_ms"] != 10:
        raise ValueError("expected the pinned 2026 release with 10 ms neural bins")
    asset = source["asset"]
    if archive.stat().st_size != asset["size"] or digest(archive) != asset["sha256"]:
        raise ValueError("2026 source archive size/SHA-256 mismatch")
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1 or val_fraction + test_fraction >= 1:
        raise ValueError("validation/test fractions must leave training sessions")
    if any((out / name).exists() for name in ("full", "metadata", "splits", "source.json")):
        raise FileExistsError("choose a fresh 2026 preparation directory")
    lexicon = cmudict.dict()
    corrections = json.loads(overrides.read_text(encoding="utf-8")) if overrides else {}
    lexicon.update(
        {word: [phones] for word, phones in corrections.get("pronunciations", {}).items()}
    )
    aliases = corrections.get("word_aliases", {})
    source |= {
        "targets": "CMUdict first pronunciation, stress removed, word boundaries included",
        "cmudict_version": version("cmudict"),
        "lexicon_sha256": hashlib.sha256(cmudict.dict_string().encode()).hexdigest(),
        "cue_corrections": corrections,
        "date_mapping": "public T15 implant date 2023-07-17 plus published post-implant day",
    }
    with zipfile.ZipFile(archive) as bundle:
        members = {}
        for entry in bundle.infolist():
            name = PurePosixPath(entry.filename).name
            match = _DAY_FILE.fullmatch(name)
            if not match or "__MACOSX" in PurePosixPath(entry.filename).parts:
                continue
            day = int(match[1])
            if day in members:
                raise ValueError("duplicate neural session in source archive")
            members[day] = entry
        days = sorted(members)
        n_val, n_test = (
            max(1, int(np.ceil(len(days) * val_fraction))),
            max(1, int(np.ceil(len(days) * test_fraction))),
        )
        if len(days) <= n_val + n_test:
            raise ValueError("source needs separate train, validation and test sessions")
        train_days, val_days = set(days[: -n_val - n_test]), set(days[-n_val - n_test : -n_test])
        out.mkdir(parents=True, exist_ok=True)
        rows, assignments = [], {}
        for day in days:
            entry = members[day]
            session = "t15." + (data.IMPLANT_DATE + timedelta(days=day)).strftime("%Y.%m.%d")
            raw = loadmat(
                io.BytesIO(bundle.read(entry)),
                variable_names=[
                    "spikepow_trials",
                    "threshcross_trials",
                    "cues",
                    "participant",
                    "session",
                    "neural_bin_size_ms",
                    "trial_description",
                ],
            )
            if (
                not {
                    "spikepow_trials",
                    "threshcross_trials",
                    "cues",
                    "participant",
                    "session",
                    "neural_bin_size_ms",
                    "trial_description",
                }
                <= raw.keys()
            ):
                raise data.DataValidationError(f"{entry.filename}: missing neural/cue variables")
            if (
                _text(raw["participant"]).lower() != "t15"
                or _text(raw["session"]) != f"t15_day{day:03d}"
                or np.asarray(raw["neural_bin_size_ms"]).size != 1
                or np.asarray(raw["neural_bin_size_ms"]).dtype.kind not in "iu"
                or int(np.asarray(raw["neural_bin_size_ms"]).ravel()[0]) != 10
            ):
                raise data.DataValidationError(
                    "publisher participant/session/bin-size metadata differs"
                )
            sbp, tc, cues = (
                _cells(raw[k], k) for k in ("spikepow_trials", "threshcross_trials", "cues")
            )
            if not sbp or len(sbp) != len(tc) or len(tc) != len(cues):
                raise data.DataValidationError(
                    "neural features and cues have different trial counts"
                )
            path = out / "full" / f"{session}.h5"
            descriptions = _cells(raw["trial_description"], "trial_description")
            if len(descriptions) == 1:
                descriptions *= len(cues)
            if len(descriptions) != len(cues):
                raise data.DataValidationError("trial descriptions do not align with neural trials")
            path.parent.mkdir(exist_ok=True)
            with h5py.File(path, "w") as file:
                file.attrs.update(
                    {
                        "format_version": 1,
                        "dataset": source["dataset"],
                        "session": session,
                        "bin_ms": 10,
                    }
                )
                for index, (power, crossings, cue) in enumerate(zip(sbp, tc, cues, strict=True)):
                    if (
                        crossings.ndim != 2
                        or crossings.shape[1] != 256
                        or crossings.shape != power.shape
                        or not np.issubdtype(crossings.dtype, np.floating)
                        or not np.issubdtype(power.dtype, np.floating)
                    ):
                        raise data.DataValidationError("expected aligned time x 256 feature types")
                    # Our established feature layout is threshold crossings before spike power.
                    features = np.concatenate([crossings, power], axis=1).astype(np.float32)
                    data._validate_features(features, entry.filename)
                    original_sentence = _text(cue)
                    sentence = canonical_cue(original_sentence, aliases)
                    targets = cue_targets(sentence, lexicon)
                    tid = f"{session}_b00_t{index:03d}"
                    partition = (
                        "train" if day in train_days else "val" if day in val_days else "test"
                    )
                    group = file.create_group(tid)
                    clip_counts = {}
                    for bin_ms in (20, 80):
                        averaged = data.downsample(features, bin_ms // 10)
                        quantized = data.quantize(averaged, 10)
                        clip_counts[bin_ms] = int((np.abs(np.rint(averaged * 10)) > 127).sum())
                        for kind, values in (
                            (f"float{bin_ms}", averaged),
                            (f"int8_{bin_ms}", quantized),
                        ):
                            group.create_dataset(
                                f"features_{kind}",
                                data=values,
                                compression="gzip",
                                compression_opts=1,
                                shuffle=True,
                            )
                    group.create_dataset("phonemes", data=targets)
                    group.attrs.update(
                        {
                            "trial": index,
                            "sentence": sentence,
                            "source_sentence": original_sentence,
                            "n_raw_steps": len(features),
                        }
                    )
                    rows.append(
                        {
                            "trial_id": tid,
                            "session": session,
                            "date": data.session_date(session).isoformat(),
                            "post_implant_day": day,
                            "block": 0,
                            "trial": index,
                            "source_split": "unassigned",
                            "source_file": entry.filename,
                            "source_bin_ms": 10,
                            "n_raw_steps": len(features),
                            "duration_s": len(features) / 100,
                            "n_phonemes": len(targets),
                            "sentence": sentence,
                            "source_sentence": original_sentence,
                            "trial_description": _text(descriptions[index]),
                            "phonemes": data.phonemes_to_text(targets),
                            "ctc_min_bins": data.ctc_min_frames(targets),
                            "clipped_values_20ms": clip_counts[20],
                            "clipped_values_80ms": clip_counts[80],
                        }
                    )
                    assignments[tid] = partition
            print(f"Prepared {session}: {len(cues)} trials ({partition})", flush=True)
    refs = [
        split.TrialRef(r["trial_id"], r["session"], 0, "unassigned", r["sentence"]) for r in rows
    ]
    split._exclude_overlaps(refs, assignments, "val", ["train"])
    split._exclude_overlaps(refs, assignments, "test", ["train", "val"])
    phoneme_refs = [
        split.TrialRef(r["trial_id"], r["session"], 0, "unassigned", r["phonemes"]) for r in rows
    ]
    split._exclude_overlaps(phoneme_refs, assignments, "val", ["train"])
    split._exclude_overlaps(phoneme_refs, assignments, "test", ["train", "val"])
    split.check_no_leakage(refs, assignments, "standard")
    split.check_no_leakage(phoneme_refs, assignments, "standard")
    counts = Counter(assignments.values())
    if any(not counts[p] for p in ("train", "val", "test")):
        raise ValueError("sentence exclusions leave an empty experiment partition")
    _write_csv(out / "metadata/trials.csv", rows)
    _write_csv(
        out / "splits/splits.csv",
        [
            {
                "trial_id": r["trial_id"],
                "split_standard": assignments[r["trial_id"]],
                "split_chronological": "unused",
            }
            for r in rows
        ],
    )
    source |= {
        "n_trials": len(rows),
        "n_sessions": len(days),
        "split_counts": dict(counts),
        "split_method": (
            "chronological whole-session holdout; sentence-overlap exclusion; "
            "block=0 means whole-session grouping"
        ),
    }
    # compact_files skips macOS AppleDouble ``._*`` companions written on exFAT/FAT drives.
    source["files"] = {p.name: digest(p) for p in data.compact_files(out / "full")}
    source["metadata_sha256"] = digest(out / "metadata/trials.csv")
    source["splits_sha256"] = digest(out / "splits/splits.csv")
    (out / "source.json").write_text(json.dumps(source, indent=2) + "\n", encoding="utf-8")
    return source


class VoiceDataset(CompactDataset):
    """Bounded-memory views of the same curated original 10 ms float trials."""

    def __init__(self, directory, splits_csv, representation, sessions=None, max_open_files=4):
        if representation not in VIEWS or max_open_files < 1:
            raise ValueError("invalid 2026 representation/file cache size")
        self.representation = representation
        self.bin_ms, self.quantized = VIEWS[representation]
        self.feature_key = "features_" + representation.removeprefix("voice2026-")
        self.source = json.loads(
            (Path(directory).parent / "source.json").read_text(encoding="utf-8")
        )
        self.dataset_name, self.version = self.source["dataset"], self.source["version"]
        self.max_open_files, self._handles, self._index = max_open_files, OrderedDict(), {}
        for path in data.compact_files(directory, sessions):
            with h5py.File(path, "r") as file:
                if (
                    file.attrs.get("dataset") != self.dataset_name
                    or file.attrs.get("bin_ms") != 10
                    or file.attrs.get("format_version") != 1
                ):
                    raise data.DataValidationError("invalid 2026 neural file header")
                session = data._decode_attr(file.attrs["session"])
                if session != path.stem:
                    raise data.DataValidationError("session differs from 2026 filename")
                data.session_date(session)
                for key, group in file.items():
                    where = f"{path}:{key}"
                    if (
                        not isinstance(group, h5py.Group)
                        or not {self.feature_key, "phonemes"} <= group.keys()
                    ):
                        raise data.DataValidationError("invalid 2026 trial group")
                    index = data._integer_attr(group.attrs, "trial", where, 0)
                    steps = data._integer_attr(group.attrs, "n_raw_steps", where, 1)
                    if key != f"{session}_b00_t{index:03d}" or key in self._index:
                        raise data.DataValidationError("duplicate/inconsistent 2026 trial identity")
                    features = group[self.feature_key]
                    n_bins = -(-steps // (self.bin_ms // 10))
                    dtype = np.int8 if self.quantized else np.float32
                    if features.shape != (n_bins, data.N_FEATURES) or features.dtype != dtype:
                        raise data.DataValidationError("invalid 2026 feature schema")
                    data._validate_sentence(group.attrs.get("sentence", ""), where)
                    labels = group["phonemes"]
                    if (
                        labels.ndim != 1
                        or not labels.shape[0]
                        or not np.issubdtype(labels.dtype, np.integer)
                    ):
                        raise data.DataValidationError("invalid 2026 label schema")
                    self._index[key] = TrialInfo(
                        key,
                        session,
                        0,
                        index,
                        "unassigned",
                        path,
                        n_bins,
                        True,
                    )
        self._load_splits(Path(splits_csv))
        partitions = [self.sessions(self.ids(p)) for p in ("train", "val", "test")]
        if (
            any(not p for p in partitions)
            or max(partitions[0]) >= min(partitions[1])
            or max(partitions[1]) >= min(partitions[2])
        ):
            raise ValueError("2026 holdout must separate chronological whole sessions")

    def load(self, trial_id):
        info = self.info(trial_id)
        group = self._file(info.path)[trial_id]
        features = group[self.feature_key][:]
        data._validate_features(features, trial_id)
        labels = data._validate_label_array(group["phonemes"][:], trial_id)
        if self.quantized:
            features = data.dequantize(features, 10)
        if len(features) < data.ctc_min_frames(labels):
            raise data.DataValidationError(f"{trial_id}: CTC-infeasible {self.bin_ms} ms view")
        return data.Trial(
            info.session,
            0,
            info.trial,
            "unassigned",
            features,
            self.bin_ms,
            labels,
            str(group.attrs["sentence"]),
            int(group.attrs["n_raw_steps"]),
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("datasets/voice2026/manifest.json"))
    parser.add_argument("--overrides", type=Path)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare(args.archive, args.out, args.manifest, overrides=args.overrides), indent=2
        )
    )


if __name__ == "__main__":  # pragma: no cover
    main()
