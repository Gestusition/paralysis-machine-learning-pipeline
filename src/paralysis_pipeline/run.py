"""One-command live model evaluation and results dashboard (no training).

Runs the trained final Tomris-Hybrid model (``ft-hybrid-trainval-s0``) and available
2026 baseline checkpoints (GRU-96, GRU-112, Tomris-Preview, Tomris-Fusion) on the
frozen ``voice2026`` test split, prints a comparison table with per-day metrics and
decoded sentence examples, and writes ``summary.json`` and ``report.html``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_SLUG = "Gestusition/paralysis-machine-learning-pipeline"
DEFAULT_PLAN = Path("experiments/tomris-hybrid-2026.json")
DEFAULT_HYBRID_CHECKPOINT = Path("artifacts/tomris-hybrid-ft/ft-hybrid-trainval-s0/best.pt")
DEFAULT_LM_MODEL = Path("artifacts/lm/fineweb-3gram.json.gz")
DEFAULT_DECODE_SETTINGS = Path(
    "artifacts/tomris-hybrid-decode/ft-proxy-holdout-fineweb/metrics.json"
)
DEFAULT_METADATA = Path("datasets/voice2026/metadata/trials.csv")
DEFAULT_SPLITS = Path("datasets/voice2026/splits/splits.csv")
DEFAULT_OVERRIDES = Path("datasets/voice2026/cue-corrections.json")
DEFAULT_OUT = Path("artifacts/run-report")
# Where ``python -m paralysis_pipeline.download --prepare artifacts/voice-source`` writes.
DEFAULT_PREPARED = Path("artifacts/voice-source/full")
FULL_TEST_TRIALS = 1750

# Frozen D2 validation-selected settings for ft-hybrid-trainval-s0 (docs/tomris-hybrid-results.md).
FROZEN_D2_SETTINGS = {"blank_penalty": 1.0, "lm_weight": 1.5, "word_bonus": 1.0}

# Concise technical novelty descriptions grounded in model.py, hybrid.py, and docs/.
MODEL_NOVELTIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "Tomris-Hybrid": (
        "Proposed Flagship Architecture (5.31M params, 20 ms float -> 80 ms causal patch)",
        (
            "Day-State Encoder (DSE): Amortized day-drift adapter (FiLM affine modulation + "
            "rank-4 per-array group remapping) inferred causally from unlabelled earlier "
            "same-day trials (Track A1), trained with coherent synthetic day transforms.",
            "Memory-Gated Scale Mixture (MGSM) Ladder: Causal recurrent state dynamically "
            "routes frame-by-frame across multi-dilation causal conv scales, paired with "
            "intermediate CTC self-conditioning.",
            "Articulator-Factored CTC Head: Fixed phoneme x articulatory-feature projection "
            "matrix with auxiliary manner/place/voicing tier CTC losses.",
            "Drift-Calibrated Blank Bias: Day-state-conditioned blank logit shift countering "
            "cross-day CTC deletion collapse; D2 adds prefix beam search + CMUdict lexicon "
            "trie + leak-filtered FineWeb 3-gram Kneser-Ney word LM.",
        ),
    ),
    "Tomris-Fusion": (
        "Array-Gated Multi-Scale Causal TCN + Residual GRU Memory (int8_80, stride-1)",
        (
            "Physical 8-Group Array Gating: Projects 4 cortical arrays (v6v/M1/55b/d6v) x "
            "2 feature types (threshold crossings & spike-band power) separately with "
            "frame-level causal softmax array gates.",
            "Multi-Scale Gated Causal TCN + GRU Fusion: Exponentially dilated (2^i) depthwise "
            "causal convs (tanh * sigmoid GLU) fused with a residual unidirectional GRU layer "
            "for full-prefix temporal memory and session-dropout unseen-day fallback.",
        ),
    ),
    "Tomris-Preview": (
        "Recurrence-Free Array-Gated Multi-Scale Causal TCN (int8_80, stride-1)",
        (
            "Physical 8-Group Array Gating: Per-array linear projections with causal "
            "frame-level softmax weighting across the 8 electrode-array/feature groups.",
            "Dilated Causal Depthwise Residual Stack: Purely convolutional exponentially "
            "dilated (2^i) causal blocks with tanh * sigmoid gating and trainable session "
            "affine adapter (identity fallback via session dropout).",
        ),
    ),
    "GRU (width 112)": (
        "Parameter-Matched Unidirectional GRU-CTC Control for Tomris-Fusion",
        (
            "Baseline Reference: 2-layer causal GRU (hidden=112) with tanh projection, "
            "trainable per-session affine embedding (session-dropout identity adapter), "
            "and a standard 41-class greedy CTC head.",
        ),
    ),
    "GRU (width 96)": (
        "Parameter-Matched Unidirectional GRU-CTC Control for Tomris-Preview",
        (
            "Baseline Reference: 2-layer causal GRU (hidden=96) with tanh projection, "
            "trainable per-session affine embedding (session-dropout identity adapter), "
            "and a standard 41-class greedy CTC head.",
        ),
    ),
}


def novelty_entries(results: Sequence[ModelResult]) -> list[dict]:
    """Return deduplicated technical novelty records in result order."""
    entries: list[dict] = []
    seen: set[str] = set()
    for item in sorted(results, key=lambda r: r.per):
        key = "Tomris-Hybrid" if item.name.startswith("Tomris-Hybrid") else item.name
        if key in seen or key not in MODEL_NOVELTIES:
            continue
        seen.add(key)
        tagline, bullets = MODEL_NOVELTIES[key]
        entries.append({"model": item.name, "tagline": tagline, "points": list(bullets)})
    return entries


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    checkpoint: Path
    representation: str = "voice2026-int8_80"
    protocol: str = "Train-only, greedy CTC (seed 0)"
    asset: str | None = None
    """File name in the ``BASELINE_RELEASE`` GitHub Release."""
    sha256: str | None = None
    """Pinned digest, equal to the frozen comparison ledger in docs/evidence."""


BASELINE_RELEASE = "models-2026-baselines"
DEFAULT_BASELINES: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        name="GRU (width 96)",
        checkpoint=Path("artifacts/voice-2026-primary/gru-s0-lr0.001/best.pt"),
        asset="gru96-s0.pt",
        sha256="9b45650db6e29c4206c0c9abbc5ab81de7d2806d1c99afe2a20513078443f911",
    ),
    BaselineSpec(
        name="GRU (width 112)",
        checkpoint=Path("artifacts/voice-2026-fusion/gru112-s0-lr0.001/best.pt"),
        asset="gru112-s0.pt",
        sha256="b9814d2724c335fc51b32167ce4c767a9c9f830c551359d58b3d2cfe518a4e17",
    ),
    BaselineSpec(
        name="Tomris-Fusion",
        checkpoint=Path("artifacts/voice-2026-fusion/tomris-fusion-s0-lr0.003/best.pt"),
        asset="tomris-fusion-s0.pt",
        sha256="a3dfd4b8409ace12d99085cdbc7fbb66274b76d8a9131ad392ca5418d9a6b3be",
    ),
    BaselineSpec(
        name="Tomris-Preview",
        checkpoint=Path("artifacts/voice-2026-primary/tomris-preview-s0-lr0.003/best.pt"),
        asset="tomris-preview-s0.pt",
        sha256="06040d191e9fd24fded1a7dbaff649b7860e5a383b749fd570b774103c5158a2",
    ),
)


@dataclass(frozen=True)
class ModelResult:
    name: str
    protocol: str
    parameters: int
    n_trials: int
    n_reference: int
    per: float
    success: float
    elapsed_s: float
    device: str
    wer: float | None = None
    is_main: bool = False


def _torch():
    """Import PyTorch lazily so ``run --help`` and error messages work without it."""
    try:
        import torch
    except ImportError as error:
        raise SystemExit(
            "run needs PyTorch, which is part of the 'training' extra. Install it with\n"
            "  uv sync --locked            (from the repository root), or\n"
            "  pip install 'paralysis-machine-learning-pipeline[training]'"
        ) from error
    return torch


def resolve_data_dir(requested: Path | None, plan_data: str | Path) -> Path | None:
    """Return the prepared ``full`` directory to evaluate, or None when none exists.

    An explicit ``--data`` wins. Otherwise the plan's ``data`` path is tried first, then the
    directory the README preparation command creates (``artifacts/voice-source/full``).
    """
    if requested is not None:
        return requested if requested.exists() else None
    for candidate in (Path(plan_data), DEFAULT_PREPARED):
        if candidate.exists():
            return candidate
    return None


def describe_mode(per_day: int | None, n_trials: int | None = None) -> str:
    """Label the run so a quick sample is never mistaken for the official test result."""
    if not per_day:
        return f"Full test split ({FULL_TEST_TRIALS:,} trials)"
    count = f", {n_trials} trials" if n_trials is not None else ""
    return (
        f"Quick sample ({per_day}/day{count}): partial estimate, "
        f"not the official {FULL_TEST_TRIALS:,}-trial test result"
    )


def find_gpu_python(root: Path = Path(".")) -> Path | None:
    """Locate a local GPU virtual-environment Python if present and different from current."""
    current = Path(sys.executable).resolve()
    candidates = (
        root / "artifacts" / ".venv-gpu" / "Scripts" / "python.exe",
        root / "artifacts" / ".venv-gpu" / "bin" / "python",
    )
    for candidate in candidates:
        if candidate.exists() and candidate.resolve() != current:
            return candidate
    return None


DEVICE_CHOICES = ("auto", "cuda", "rocm", "xpu", "oneapi", "mps", "cpu")
NO_GPU_LABEL = "CPU (no CUDA, ROCm, XPU or MPS GPU available)"


def _mps_available() -> bool:
    """Return True when Apple Silicon Metal Performance Shaders (MPS) is available."""
    mps = getattr(_torch().backends, "mps", None)
    return bool(mps is not None and mps.is_available())


def _rocm_build() -> bool:
    """Return True for a PyTorch build on AMD ROCm/HIP (which reuses the ``cuda`` device)."""
    return getattr(_torch().version, "hip", None) is not None


def _xpu_available() -> bool:
    """Return True when an Intel oneAPI XPU is usable; False on builds without ``torch.xpu``."""
    xpu = getattr(_torch(), "xpu", None)
    try:
        return bool(xpu is not None and xpu.is_available())
    except RuntimeError, AttributeError:
        return False


def _xpu_label() -> str:
    try:
        return f"Intel oneAPI XPU ({_torch().xpu.get_device_name(0)})"
    except RuntimeError, AttributeError:
        return "Intel oneAPI XPU"


def resolve_device(requested: str = "auto") -> tuple[str, str]:
    """Resolve the PyTorch device and a display label.

    ``auto`` prefers NVIDIA CUDA or AMD ROCm, then Intel oneAPI XPU, then Apple Silicon MPS,
    then CPU. ROCm builds of PyTorch expose AMD GPUs through the ``cuda`` device, so
    ``rocm`` returns ``cuda`` with an AMD label; ``oneapi`` is an alias for ``xpu``.
    """
    if requested == "oneapi":
        requested = "xpu"
    if requested not in DEVICE_CHOICES:
        raise ValueError("device must be one of " + ", ".join(DEVICE_CHOICES))
    if requested == "cpu":
        return "cpu", "CPU"
    torch = _torch()
    has_gpu = torch.cuda.is_available()
    rocm = has_gpu and _rocm_build()
    if requested == "cuda":
        if rocm:
            raise ValueError(
                "CUDA requested but this PyTorch build drives an AMD GPU through ROCm; "
                "use --device rocm or auto"
            )
        if not has_gpu:
            raise ValueError("CUDA requested but unavailable in this Python environment")
        return "cuda", f"CUDA ({torch.cuda.get_device_name(0)})"
    if requested == "rocm":
        if not rocm:
            raise ValueError(
                "AMD ROCm requested but unavailable in this Python environment "
                "(it needs a ROCm build of PyTorch and a supported AMD GPU)"
            )
        return "cuda", f"AMD ROCm ({torch.cuda.get_device_name(0)})"
    if requested == "xpu":
        if not _xpu_available():
            raise ValueError(
                "Intel oneAPI XPU requested but unavailable in this Python environment "
                "(it needs a PyTorch build with torch.xpu and a supported Intel GPU)"
            )
        return "xpu", _xpu_label()
    if requested == "mps":
        if not _mps_available():
            raise ValueError("MPS requested but unavailable in this Python environment")
        return "mps", "Apple Silicon MPS (Metal GPU)"
    if has_gpu:
        return resolve_device("rocm" if rocm else "cuda")
    if _xpu_available():
        return "xpu", _xpu_label()
    if _mps_available():
        return "mps", "Apple Silicon MPS (Metal GPU)"
    return "cpu", NO_GPU_LABEL


def wants_gpu_environment(requested: str) -> bool:
    """True when ``artifacts/.venv-gpu`` should be tried: the requested GPU is missing here.

    ``auto`` only switches when this environment has no GPU backend at all; an explicit
    ``cuda``/``rocm``/``xpu`` switches when that backend is unavailable. ``cpu`` and ``mps``
    never switch (the GPU environment targets CUDA, ROCm and XPU builds).
    """
    if requested in ("cpu", "mps"):
        return False
    if requested == "auto":
        return resolve_device("auto")[0] == "cpu"
    try:
        resolve_device(requested)
    except ValueError:
        return True
    return False


def load_decode_settings(path: Path = DEFAULT_DECODE_SETTINGS) -> dict[str, float]:
    """Load frozen D2 decoder settings from metrics.json or fall back to frozen constants."""
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "settings" in payload:
            return {k: float(v) for k, v in payload["settings"].items()}
    return dict(FROZEN_D2_SETTINGS)


def load_sentences(metadata: Path = DEFAULT_METADATA) -> dict[str, str]:
    """Map trial_id -> canonical sentence text from trials.csv."""
    with metadata.open(newline="", encoding="utf-8") as file:
        return {row["trial_id"]: row["sentence"] for row in csv.DictReader(file)}


def select_trial_ids(
    ids: Sequence[str],
    sessions: dict[str, str],
    *,
    per_day: int | None = None,
    context_prefix: int = 32,
) -> tuple[list[str], list[str]]:
    """Select evaluation IDs and any extra earlier same-day IDs needed for A1 context.

    When ``per_day`` is None, returns all ``ids`` for both evaluation and context.
    When ``per_day`` is set, picks up to ``per_day`` trials per day (after up to
    ``context_prefix`` earlier trials when available so Track A1 has causal context).
    """
    if per_day is None:
        all_ids = list(ids)
        return all_ids, all_ids
    if per_day < 1:
        raise ValueError("per_day must be positive")
    by_day: dict[str, list[str]] = {}
    for tid in ids:
        by_day.setdefault(sessions[tid], []).append(tid)
    eval_ids: list[str] = []
    context_ids: list[str] = []
    for day in sorted(by_day):
        day_ids = by_day[day]
        if len(day_ids) <= per_day:
            chosen = day_ids
            ctx = day_ids
        else:
            start = min(context_prefix, len(day_ids) - per_day)
            chosen = day_ids[start : start + per_day]
            ctx = day_ids[: start + per_day]
        eval_ids.extend(chosen)
        context_ids.extend(ctx)
    return eval_ids, context_ids


def ensure_release_asset(
    target: Path,
    release_tag: str,
    *,
    repo: str = REPO_SLUG,
    download: bool = True,
    runner=subprocess.run,
) -> bool:
    """Ensure ``target`` exists, optionally downloading its GitHub Release via ``gh``."""
    if target.exists():
        return True
    if not download or shutil.which("gh") is None:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "gh",
        "release",
        "download",
        release_tag,
        "--repo",
        repo,
        "--dir",
        str(target.parent),
        "--clobber",
    ]
    result = runner(command, check=False)
    return result.returncode == 0 and target.exists()


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def ensure_baseline_checkpoint(
    spec: BaselineSpec,
    *,
    release: str = BASELINE_RELEASE,
    repo: str = REPO_SLUG,
    download: bool = True,
    runner=subprocess.run,
) -> str | None:
    """Make ``spec.checkpoint`` a verified copy of the pinned release asset.

    Returns ``None`` when the checkpoint is ready, otherwise why it was skipped. A local
    file with the wrong SHA-256 is never evaluated; it is replaced only by a download
    whose digest matches the pin. Downloads go to a temporary directory next to the
    target, because ``gh release download`` names files after the asset, not the path.
    """
    target = spec.checkpoint
    if target.exists():
        if spec.sha256 is None or _sha256(target) == spec.sha256:
            return None
        reason = "local checkpoint SHA-256 mismatch"
    else:
        reason = "checkpoint missing"
    if spec.asset is None or spec.sha256 is None:
        return reason
    if not download:
        return f"{reason}; downloads disabled (--no-download)"
    if shutil.which("gh") is None:
        return f"{reason}; gh CLI not found to download release '{release}'"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".download-") as staging:
        command = [
            "gh",
            "release",
            "download",
            release,
            "--repo",
            repo,
            "--pattern",
            spec.asset,
            "--dir",
            staging,
            "--clobber",
        ]
        downloaded = Path(staging) / spec.asset
        if runner(command, check=False).returncode != 0 or not downloaded.exists():
            return f"{reason}; download of '{spec.asset}' from '{release}' failed"
        if _sha256(downloaded) != spec.sha256:
            return f"{reason}; downloaded '{spec.asset}' failed SHA-256 verification"
        downloaded.replace(target)
    return None


def per_day_breakdown(
    records: Sequence[dict],
    *,
    errors_key: str = "errors",
) -> list[dict]:
    """Aggregate corpus PER and success rate per session/day."""
    grouped: dict[str, list[int]] = {}
    for record in records:
        session = record["session"]
        bucket = grouped.setdefault(session, [0, 0, 0])
        bucket[0] += 1
        bucket[1] += int(record[errors_key])
        bucket[2] += len(record["reference"])
    rows = []
    for session in sorted(grouped):
        n_trials, errors, tokens = grouped[session]
        per = errors / tokens if tokens else 0.0
        rows.append(
            {
                "session": session,
                "n_trials": n_trials,
                "n_reference": tokens,
                "errors": errors,
                "per": per,
                "success": 1.0 - per,
            }
        )
    return rows


def build_session_timeline(
    splits_path: Path,
    test_day_rows: Sequence[dict],
) -> list[dict]:
    """Build the full chronological table of all T15 sessions (train/val/test)."""
    if not splits_path.exists():
        return [dict(row, split="test") for row in test_day_rows]
    counts: dict[str, dict[str, int]] = {}
    with splits_path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            session = row["trial_id"].split("_")[0]
            split = row["split_standard"]
            if split not in ("train", "val", "test"):
                continue
            bucket = counts.setdefault(session, {})
            bucket[split] = bucket.get(split, 0) + 1
    test_by_session = {r["session"]: r for r in test_day_rows}
    timeline: list[dict] = []
    for session in sorted(counts):
        split_counts = counts[session]
        split = max(split_counts, key=split_counts.__getitem__)
        n_trials = split_counts[split]
        measured = test_by_session.get(session)
        timeline.append(
            {
                "session": session,
                "split": split,
                "n_trials": measured["n_trials"] if measured else n_trials,
                "per": measured["per"] if measured else None,
                "success": measured["success"] if measured else None,
            }
        )
    return timeline


def collect_samples(
    hybrid_rows: Sequence[dict],
    sentences: dict[str, str],
    *,
    baseline_records: Sequence[dict] | None = None,
    count: int = 6,
) -> list[dict]:
    """Collect decoded sentence examples covering every evaluated test day."""
    if count < 1 or not hybrid_rows:
        return []
    baseline_by_id = {r["trial_id"]: r for r in baseline_records} if baseline_records else {}
    by_day: dict[str, list[dict]] = {}
    for row in hybrid_rows:
        by_day.setdefault(row["session"], []).append(row)
    days = sorted(by_day)
    picked: list[dict] = []
    round_idx = 0
    while len(picked) < min(count, len(hybrid_rows)):
        for day in days:
            bucket = by_day[day]
            if round_idx < len(bucket) and len(picked) < count:
                picked.append(bucket[round_idx])
        round_idx += 1
    samples = []
    for row in picked:
        tid = row["trial_id"]
        ref_tokens = len(row["reference"])
        err_key = "system_errors" if "system_errors" in row else "errors"
        hybrid_per = row[err_key] / ref_tokens if ref_tokens else 0.0
        predicted_text = " ".join(row["words"]) if "words" in row else "(greedy phonemes only)"
        base = baseline_by_id.get(tid)
        base_per = (base["errors"] / len(base["reference"])) if base else None
        samples.append(
            {
                "trial_id": tid,
                "session": row["session"],
                "reference_sentence": sentences.get(tid, ""),
                "predicted_sentence": predicted_text,
                "hybrid_per": hybrid_per,
                "baseline_per": base_per,
            }
        )
    return samples


def format_terminal_report(
    results: Sequence[ModelResult],
    day_rows: Sequence[dict],
    samples: Sequence[dict],
    *,
    device_label: str,
    mode_label: str,
    skipped: Sequence[str] = (),
) -> str:
    """Format a clean, readable terminal summary."""
    ordered = sorted(results, key=lambda r: r.per)
    lines = [
        "=" * 84,
        "  PARALYSIS ML PIPELINE — LIVE MODEL EVALUATION SUMMARY",
        f"  Device: {device_label} | Mode: {mode_label}",
        "=" * 84,
        "",
        f"{'Model':<34} {'Success':>9} {'PER':>8} {'WER':>8} {'Params':>10} {'Time':>7}",
        "-" * 84,
    ]
    for item in ordered:
        tag = " *" if item.is_main else ""
        name = (item.name + tag)[:34]
        wer_str = f"{item.wer * 100:6.2f}%" if item.wer is not None else "      —"
        lines.append(
            f"{name:<34} {item.success * 100:8.2f}% {item.per * 100:7.2f}% "
            f"{wer_str:>8} {item.parameters:>10,} {item.elapsed_s:6.1f}s"
        )
    lines.append("-" * 84)
    lines.append(
        "  * Main final model (ft-hybrid-trainval-s0). Lower PER / higher Success is better."
    )
    if skipped:
        lines.append("")
        lines.append("  Skipped: " + ", ".join(skipped))
    novelties = novelty_entries(results)
    if novelties:
        lines.extend(["", "  Model Technical Novelties & Architectures:"])
        for entry in novelties:
            lines.append(f"  * {entry['model']} — {entry['tagline']}")
            for point in entry["points"]:
                lines.append(f"      - {point}")
    if day_rows:
        lines.extend(
            [
                "",
                f"  T15 chronological sessions ({len(day_rows)} days; live metrics on test):",
                f"  {'#':>2}  {'Session':<18} {'Split':<6} {'Trials':>7} {'PER':>8} {'Success':>9}",
                "  " + "-" * 56,
            ]
        )
        for idx, day in enumerate(day_rows, 1):
            split_label = day.get("split", "test")
            per_str = f"{day['per'] * 100:7.2f}%" if day["per"] is not None else "       —"
            suc_str = f"{day['success'] * 100:8.2f}%" if day["success"] is not None else "        —"
            lines.append(
                f"  {idx:>2}  {day['session']:<18} {split_label:<6} "
                f"{day['n_trials']:>7} {per_str:>8} {suc_str:>9}"
            )
        if any(day.get("split") in ("train", "val") for day in day_rows):
            lines.append(
                "  Note: train/val days were seen during training/fine-tuning and are not scored "
                "to prevent data leakage; official PER/Success uses unseen test days only."
            )
    if samples:
        lines.extend(["", "  Sample test predictions (Tomris-Hybrid):"])
        for idx, sample in enumerate(samples, 1):
            base_part = (
                f" | Baseline PER: {sample['baseline_per'] * 100:.1f}%"
                if sample["baseline_per"] is not None
                else ""
            )
            lines.append(
                f"  [{idx}] {sample['trial_id']} "
                f"(Hybrid PER: {sample['hybrid_per'] * 100:.1f}%{base_part})"
            )
            lines.append(f"      Ref : {sample['reference_sentence']}")
            lines.append(f"      Pred: {sample['predicted_sentence']}")
    lines.append("=" * 84)
    return "\n".join(lines)


def render_html_report(
    results: Sequence[ModelResult],
    day_rows: Sequence[dict],
    samples: Sequence[dict],
    *,
    device_label: str,
    mode_label: str,
) -> str:
    """Render a self-contained HTML dashboard for presentation and inspection."""
    ordered = sorted(results, key=lambda r: r.per)
    table_rows = []
    for item in ordered:
        badge = '<span class="badge">MAIN</span>' if item.is_main else ""
        wer_cell = f"{item.wer * 100:.2f}%" if item.wer is not None else "—"
        width = max(1.0, min(100.0, item.success * 100.0))
        bar_cls = "bar main-bar" if item.is_main else "bar"
        table_rows.append(
            "<tr>"
            f"<td><strong>{html.escape(item.name)}</strong> {badge}"
            f"<div class='sub'>{html.escape(item.protocol)}</div></td>"
            f"<td><div class='bar-wrap'><div class='{bar_cls}' style='width:{width:.1f}%'></div>"
            f"<span>{item.success * 100:.2f}%</span></div></td>"
            f"<td class='num'>{item.per * 100:.2f}%</td>"
            f"<td class='num'>{wer_cell}</td>"
            f"<td class='num'>{item.parameters:,}</td>"
            f"<td class='num'>{item.elapsed_s:.1f}s</td>"
            "</tr>"
        )
    day_html_rows = []
    for idx, d in enumerate(day_rows, 1):
        per_cell = f"{d['per'] * 100:.2f}%" if d["per"] is not None else "—"
        suc_cell = f"{d['success'] * 100:.2f}%" if d["success"] is not None else "—"
        day_html_rows.append(
            "<tr>"
            f"<td class='num'>{idx}</td>"
            f"<td>{html.escape(d['session'])}</td>"
            f"<td>{html.escape(d.get('split', 'test'))}</td>"
            f"<td class='num'>{d['n_trials']}</td>"
            f"<td class='num'>{per_cell}</td>"
            f"<td class='num'>{suc_cell}</td>"
            "</tr>"
        )
    day_html = "".join(day_html_rows)
    sample_html = "".join(
        "<tr>"
        f"<td><code>{html.escape(s['trial_id'])}</code></td>"
        f"<td>{html.escape(s['reference_sentence'])}</td>"
        f"<td>{html.escape(s['predicted_sentence'])}</td>"
        f"<td class='num'>{s['hybrid_per'] * 100:.1f}%</td>"
        "</tr>"
        for s in samples
    )
    novelty_html = "".join(
        "<div class='nov-item'>"
        f"<strong>{html.escape(e['model'])}</strong> "
        f"<span class='sub'>&mdash; {html.escape(e['tagline'])}</span>"
        "<ul>" + "".join(f"<li>{html.escape(p)}</li>" for p in e["points"]) + "</ul></div>"
        for e in novelty_entries(results)
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Paralysis ML Pipeline — Live Evaluation Report</title>
<style>
  :root {{
    --bg:#0f172a; --card:#1e293b; --text:#e2e8f0;
    --muted:#94a3b8; --accent:#38bdf8; --ok:#22c55e;
  }}
  body {{
    font-family: system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 2rem;
  }}
  .wrap {{ max-width: 1080px; margin: 0 auto; }}
  h1 {{ margin: 0 0 .25rem; font-size: 1.6rem; }}
  .meta {{ color: var(--muted); margin-bottom: 1.5rem; font-size: .92rem; }}
  .card {{
    background: var(--card); border-radius: 12px; padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem; box-shadow: 0 4px 16px rgba(0,0,0,.25);
  }}
  h2 {{ margin: 0 0 1rem; font-size: 1.1rem; color: var(--accent); }}
  table {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
  th, td {{
    padding: .6rem .5rem; border-bottom: 1px solid #334155;
    text-align: left; vertical-align: middle;
  }}
  th {{ color: var(--muted); font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .sub {{ color: var(--muted); font-size: .78rem; margin-top: .15rem; }}
  .badge {{
    background: var(--ok); color: #052e16; font-size: .7rem; font-weight: 700;
    padding: .12rem .4rem; border-radius: 999px; margin-left: .35rem;
  }}
  .bar-wrap {{ display: flex; align-items: center; gap: .6rem; min-width: 180px; }}
  .bar {{ height: 10px; border-radius: 6px; background: var(--accent); }}
  .main-bar {{ background: var(--ok); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Paralysis ML Pipeline — Live Model Evaluation</h1>
  <div class="meta">
    Device: {html.escape(device_label)} &middot; Mode: {html.escape(mode_label)}
  </div>
  <div class="card">
    <h2>Model Comparison (sorted by PER)</h2>
    <table>
      <thead><tr>
        <th>Model</th><th>Success (1 &minus; PER)</th><th class="num">PER</th>
        <th class="num">WER</th><th class="num">Params</th><th class="num">Time</th>
      </tr></thead>
      <tbody>{"".join(table_rows)}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Model Technical Novelties &amp; Architectures</h2>
    {novelty_html}
  </div>
  <div class="card">
    <h2>T15 Chronological Sessions ({len(day_rows)} days)</h2>
    <p class="sub">train/val days were seen during training/fine-tuning and are not scored to
    prevent data leakage; official PER/Success is measured strictly on unseen test days.</p>
    <table>
      <thead><tr>
        <th class="num">#</th><th>Session</th><th>Split</th>
        <th class="num">Trials</th><th class="num">PER</th><th class="num">Success</th>
      </tr></thead>
      <tbody>{day_html}</tbody>
    </table>
  </div>
  <div class="card">
    <h2>Sample Test Predictions (Tomris-Hybrid)</h2>
    <table>
      <thead><tr>
        <th>Trial ID</th><th>Reference</th>
        <th>Predicted</th><th class="num">Hybrid PER</th>
      </tr></thead>
      <tbody>{sample_html}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def evaluate_baseline_checkpoint(
    spec: BaselineSpec,
    dataset,
    trial_ids: Sequence[str],
    device: str,
) -> tuple[ModelResult, list[dict]]:
    """Load and evaluate a baseline checkpoint without training."""
    from paralysis_pipeline.evaluate import evaluate
    from paralysis_pipeline.train import load_checkpoint

    started = time.monotonic()
    model, vocabulary, standardizer, _payload = load_checkpoint(spec.checkpoint, device=device)
    params = sum(p.numel() for p in model.parameters())
    metrics, records = evaluate(
        model,
        dataset,
        trial_ids,
        vocabulary,
        standardizer,
        batch_size=32,
        device=device,
    )
    elapsed = time.monotonic() - started
    result = ModelResult(
        name=spec.name,
        protocol=spec.protocol,
        parameters=params,
        n_trials=metrics["n_trials"],
        n_reference=metrics["n_reference"],
        per=metrics["per"],
        success=1.0 - metrics["per"],
        elapsed_s=elapsed,
        device=device,
    )
    return result, records


def evaluate_hybrid_checkpoint(
    checkpoint: Path,
    dataset,
    eval_ids: Sequence[str],
    context_ids: Sequence[str],
    device: str,
    *,
    keep_log_probs: bool = True,
) -> tuple[ModelResult, list[dict], dict]:
    """Load and evaluate Tomris-Hybrid (Track A1) without training."""
    from paralysis_pipeline.hybrid import parameter_count
    from paralysis_pipeline.hybrid_train import (
        ContextBank,
        HybridTrainConfig,
        config_from_json,
        evaluate_hybrid,
        load_hybrid,
    )

    started = time.monotonic()
    model, vocabulary, standardizer, payload = load_hybrid(checkpoint, device=device)
    config = config_from_json(HybridTrainConfig, payload["train_config"])
    bank = ContextBank(dataset, list(context_ids), standardizer, config.bank_frames, keep=set())
    metrics, records, posteriors = evaluate_hybrid(
        model,
        dataset,
        list(eval_ids),
        bank,
        standardizer,
        vocabulary,
        track="A1",
        context_limit=config.eval_context,
        batch_size=config.eval_batch_size,
        device=device,
        keep_log_probs=keep_log_probs,
    )
    elapsed = time.monotonic() - started
    result = ModelResult(
        name="Tomris-Hybrid (A1, D0 greedy)",
        protocol="ft-hybrid-trainval-s0, Track A1, greedy CTC",
        parameters=parameter_count(model),
        n_trials=metrics["n_trials"],
        n_reference=metrics["n_reference"],
        per=metrics["per"],
        success=1.0 - metrics["per"],
        elapsed_s=elapsed,
        device=device,
        is_main=not keep_log_probs,
    )
    return result, records, posteriors


def decode_hybrid_lm(
    records: Sequence[dict],
    posteriors: dict,
    sentences: dict[str, str],
    lm_model: Path,
    overrides_path: Path,
    settings: dict[str, float],
    *,
    parameters: int,
    workers: int,
    device_label: str = "cpu",
) -> tuple[ModelResult, list[dict]]:
    """Run D2 lexicon + FineWeb 3-gram LM decoding on Hybrid log-posteriors."""
    from paralysis_pipeline.decode_eval import score
    from paralysis_pipeline.lm_text import load_model

    started = time.monotonic()
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")).get("pronunciations", {})
    lexicon, lm, _provenance = load_model(lm_model, overrides=overrides)
    metrics, decoded_rows = score(
        records,
        posteriors,
        sentences,
        lexicon,
        lm,
        settings,
        workers=workers,
        lm_file=lm_model,
        overrides=overrides,
    )
    elapsed = time.monotonic() - started
    result = ModelResult(
        name="Tomris-Hybrid (A1, D2 + LM)",
        protocol="ft-hybrid-trainval-s0, Track A1, FineWeb 3-gram LM",
        parameters=parameters,
        n_trials=metrics["n_trials"],
        n_reference=metrics["n_reference"],
        per=metrics["system_per"],
        success=1.0 - metrics["system_per"],
        wer=metrics["wer"],
        elapsed_s=elapsed,
        device=device_label,
        is_main=True,
    )
    return result, decoded_rows


def write_baseline_predictions(out: Path, records: dict[str, list[dict]]) -> dict[str, Path]:
    """Write each baseline's per-trial greedy records for ``reporting --predictions``."""
    paths = {}
    if records:
        directory = out / "predictions"
        directory.mkdir(parents=True, exist_ok=True)
        for name, rows in records.items():
            slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
            path = directory / f"{slug}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            paths[name] = path
    return paths


# One loaded FineWeb 3-gram LM + lexicon is about 1.2 GB of Python objects, and every D2
# worker loads its own copy next to the one in the main process.
# 14 GB threshold (rather than 16 GB) avoids false positives on 16 GB laptops where an
# integrated GPU reserves 0.5-2 GB of physical RAM from the OS total.
LOW_MEMORY_BYTES = 14_000_000_000
LM_WORKER_BYTES = 1_500_000_000
MEMORY_RESERVE_BYTES = 3_000_000_000


def physical_memory() -> int | None:
    """Total physical memory in bytes on POSIX and Windows, or None if unavailable."""
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except AttributeError, ValueError, OSError:
        pass
    if sys.platform == "win32":  # pragma: no cover - Windows-only ctypes path
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx(dwLength=ctypes.sizeof(_MemoryStatusEx))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    return None


def memory_safe_workers(requested: int, total_memory: int | None) -> int:
    """Cap D2 LM workers only on low-memory machines (< 14 GB reported RAM).

    Each worker holds a full LM; on an 8 GB machine eight of them exhaust memory and can
    take the whole computer down, so machines below ``LOW_MEMORY_BYTES`` are limited to
    what fits beside a fixed reserve for the main process, posteriors and OS. Machines
    with at least 14 GB of reported RAM (including 16 GB systems with iGPU-reserved RAM)
    are never capped.
    """
    requested = max(1, requested)
    if total_memory is None or total_memory >= LOW_MEMORY_BYTES:
        return requested
    fits = (total_memory - MEMORY_RESERVE_BYTES) // LM_WORKER_BYTES
    return max(1, min(requested, int(fits)))


ARTICLE_TEX = Path("article/main.tex")
LATEX_AUX_SUFFIXES = (".aux", ".bbl", ".blg", ".log", ".out", ".fls", ".fdb_latexmk", ".toc")
LATEX_ENGINES = ("tectonic", "latexmk", "pdflatex", "xelatex")
LATEX_INSTALL_HINT = (
    "No LaTeX compiler found on PATH (looked for tectonic, latexmk, pdflatex, xelatex).\n"
    "      Install one of:\n"
    "        tectonic   (small, self-contained: https://tectonic-typesetting.github.io, "
    "brew/conda/cargo install tectonic)\n"
    "        TeX Live   (Linux/Windows), MacTeX (macOS) or MiKTeX (Windows)\n"
    "      or upload article/main.tex, references.bib and figures/ to Overleaf."
)


def latex_plan(stem: str, which=shutil.which) -> tuple[str, list[list[str]]] | None:
    """Pick the first available TeX toolchain and the commands that build ``<stem>.pdf``."""
    for name in LATEX_ENGINES:
        engine = which(name)
        if engine is None:
            continue
        if name == "tectonic":
            return name, [[engine, "-X", "compile", f"{stem}.tex"]]
        if name == "latexmk":
            return name, [
                [engine, "-pdf", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"]
            ]
        bibtex = which("bibtex")
        if bibtex is None:
            continue
        tex = [engine, "-interaction=nonstopmode", "-halt-on-error", stem]
        return f"{name} + bibtex", [tex, [bibtex, stem], tex, tex]
    return None


def tex_error_lines(output: str, limit: int = 15) -> list[str]:
    """The TeX error lines (``! ...`` and the ``l.<n>`` context), else the output's tail."""
    lines = output.splitlines()
    picked = [
        line
        for i, line in enumerate(lines)
        if line.startswith("!") or (line.startswith("l.") and i and lines[i - 1].strip())
    ]
    return (picked or lines)[-limit:]


def build_latex_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run latex",
        description="Compile the article (article/main.tex + references.bib + figures/) to PDF. "
        "Needs no PyTorch and no prepared data.",
    )
    parser.add_argument("--tex", type=Path, default=ARTICLE_TEX, help="main .tex file")
    parser.add_argument("--out-pdf", type=Path, help="also copy the PDF to this path")
    parser.add_argument(
        "--regenerate-figures",
        action="store_true",
        help="rerun article/generate_figures.py first (needs artifacts/report/report.json)",
    )
    parser.add_argument(
        "--clean", action="store_true", help="remove LaTeX auxiliary files after a build"
    )
    return parser


def compile_latex(argv: Sequence[str], *, which=None, runner=None) -> int:
    """``run latex``: build the article PDF with the first TeX toolchain found."""
    args = build_latex_parser().parse_args(list(argv))
    which, runner = which or shutil.which, runner or subprocess.run
    tex = args.tex
    directory, stem = tex.parent, tex.stem
    missing = [p for p in (tex, directory / "references.bib") if not p.exists()]
    if missing:
        print(
            f"[run latex] Missing {', '.join(map(str, missing))}. "
            "Run this command from the repository root.",
            file=sys.stderr,
        )
        return 1
    if args.regenerate_figures:
        script, report = directory / "generate_figures.py", Path("artifacts/report/report.json")
        if not script.exists() or not report.exists():
            print(
                f"[run latex] --regenerate-figures needs {script} and {report}; "
                "build the report first (python -m paralysis_pipeline.reporting).",
                file=sys.stderr,
            )
            return 1
        print(f"[run latex] Regenerating figures with {script}...", flush=True)
        if runner([sys.executable, str(script)], check=False).returncode != 0:
            print("[run latex] Figure generation failed.", file=sys.stderr)
            return 1
    plan = latex_plan(stem, which)
    if plan is None:
        print(f"[run latex] {LATEX_INSTALL_HINT}", file=sys.stderr)
        return 1
    engine, commands = plan
    print(f"[run latex] Compiling {tex} with {engine}...", flush=True)
    started = time.monotonic()
    for command in commands:
        completed = runner(command, cwd=directory, capture_output=True, text=True, check=False)
        # BibTeX exits 1 for warnings (for example an unused field); 2 and above are errors.
        bibtex_warning = Path(command[0]).stem.lower() == "bibtex" and completed.returncode == 1
        if completed.returncode != 0 and not bibtex_warning:
            output = (completed.stdout or "") + (completed.stderr or "")
            print(
                f"[run latex] {Path(command[0]).name} failed (exit {completed.returncode}):\n"
                + "\n".join(f"      {line}" for line in tex_error_lines(output)),
                file=sys.stderr,
            )
            return 1
    pdf = directory / f"{stem}.pdf"
    if not pdf.exists() or pdf.stat().st_size == 0:
        print(f"[run latex] {engine} finished but {pdf} is missing or empty.", file=sys.stderr)
        return 1
    if args.out_pdf and args.out_pdf.resolve() != pdf.resolve():
        args.out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf, args.out_pdf)
    if args.clean:
        for suffix in LATEX_AUX_SUFFIXES:
            (directory / f"{stem}{suffix}").unlink(missing_ok=True)
    target = args.out_pdf or pdf
    print(
        f"[run latex] Built {target} ({pdf.stat().st_size / 1024:.0f} KiB) with {engine} "
        f"in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run",
        description="Run trained paralysis speech decoders (no training) and report live results.",
        epilog="`run latex` compiles article/main.tex into article/main.pdf instead "
        "(see `run latex --help`).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast demo mode: evaluate 5 trials per test day (30 total) instead of all 1,750.",
    )
    parser.add_argument(
        "--per-day",
        type=int,
        default=None,
        help="Evaluate at most N test trials per day (overrides --quick).",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="Execution device for neural models: auto (CUDA/ROCm -> Intel XPU -> MPS -> "
        "CPU), cuda (NVIDIA), rocm (AMD), xpu or oneapi (Intel), mps (Apple) or cpu.",
    )
    parser.add_argument(
        "--no-lm",
        action="store_true",
        help="Skip D2 FineWeb 3-gram LM beam decoding (faster, neural greedy only).",
    )
    parser.add_argument(
        "--hybrid-only",
        action="store_true",
        help="Evaluate only the main Tomris-Hybrid model (skip older baselines).",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not automatically download missing release assets via gh CLI.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 4),
        help="CPU worker processes for D2 LM beam search (capped so that their ~1.2 GB "
        "LM copies fit in physical memory).",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=6,
        help="Number of decoded sentence examples to display across all test days (default: 6).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Prepared voice2026 'full' directory (default: from plan).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory for summary.json and report.html.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv[:1] == ["latex"]:
        return compile_latex(raw_argv[1:])
    if "--latex" in raw_argv:
        return compile_latex([a for a in raw_argv if a != "--latex"])
    args = build_parser().parse_args(raw_argv)
    _torch()
    if os.environ.get("PARALYSIS_RUN_NO_REEXEC") != "1" and wants_gpu_environment(args.device):
        gpu_python = find_gpu_python()
        if gpu_python is not None:  # pragma: no cover - needs a second local interpreter
            env = os.environ.copy()
            env["PARALYSIS_RUN_NO_REEXEC"] = "1"
            src_dir = str(Path("src").resolve())
            existing = env.get("PYTHONPATH", "")
            env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing}" if existing else src_dir
            completed = subprocess.run(
                [str(gpu_python), "-m", "paralysis_pipeline.run", *raw_argv],
                env=env,
                check=False,
            )
            return int(completed.returncode)
    try:
        device, device_label = resolve_device(args.device)
    except ValueError as error:
        print(f"[run] {error}", file=sys.stderr)
        return 1
    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    per_day = args.per_day if args.per_day is not None else (5 if args.quick else None)
    print(f"[run] Device: {device_label} | Mode: {describe_mode(per_day)}", flush=True)

    from paralysis_pipeline import voice
    from paralysis_pipeline.hybrid_train import load_plan, verify_frozen_plan

    if not DEFAULT_PLAN.exists():
        print(
            f"[run] Plan not found: {DEFAULT_PLAN}. Run this command from the repository root.",
            file=sys.stderr,
        )
        return 1
    plan = load_plan(DEFAULT_PLAN)
    try:
        verify_frozen_plan(plan)
    except ValueError as error:
        print(f"[run] Refusing to evaluate the test split: {error}", file=sys.stderr)
        return 1
    data_dir = resolve_data_dir(args.data, plan["data"])
    if data_dir is None:
        looked = [args.data] if args.data is not None else [Path(plan["data"]), DEFAULT_PREPARED]
        print(
            "[run] Prepared dataset not found (looked at: "
            + ", ".join(str(p) for p in looked)
            + ").\n"
            "      Prepare it with:\n"
            "        python -m paralysis_pipeline.download --dir artifacts "
            "--prepare artifacts/voice-source\n"
            "      then rerun `run` (it finds artifacts/voice-source/full automatically), "
            "or pass --data <prepared>/full.",
            file=sys.stderr,
        )
        return 1
    print(f"[run] Data: {data_dir}", flush=True)

    download = not args.no_download
    if not DEFAULT_HYBRID_CHECKPOINT.exists():
        print("[run] Downloading main model (model-ft-hybrid-trainval-s0)...", flush=True)
        ensure_release_asset(
            DEFAULT_HYBRID_CHECKPOINT, "model-ft-hybrid-trainval-s0", download=download
        )
    if not args.no_lm and not DEFAULT_LM_MODEL.exists():
        print("[run] Downloading FineWeb 3-gram LM (lm-fineweb-3gram)...", flush=True)
        ensure_release_asset(DEFAULT_LM_MODEL, "lm-fineweb-3gram", download=download)

    if not DEFAULT_HYBRID_CHECKPOINT.exists():
        print(
            f"[run] Main model checkpoint missing: {DEFAULT_HYBRID_CHECKPOINT}\n"
            "      Install/login gh CLI or download release 'model-ft-hybrid-trainval-s0'.",
            file=sys.stderr,
        )
        return 1

    sentences = load_sentences(DEFAULT_METADATA)
    hybrid_ds = voice.VoiceDataset(data_dir, DEFAULT_SPLITS, plan["representation"])
    all_test_ids = hybrid_ds.ids("test")
    session_map = {tid: hybrid_ds.info(tid).session for tid in all_test_ids}
    eval_ids, context_ids = select_trial_ids(all_test_ids, session_map, per_day=per_day)
    mode_label = describe_mode(per_day, len(eval_ids))

    results: list[ModelResult] = []
    skipped: list[str] = []
    use_lm = (not args.no_lm) and DEFAULT_LM_MODEL.exists()

    print(
        f"[run] Evaluating Tomris-Hybrid (ft-hybrid-trainval-s0) on {len(eval_ids)} trials...",
        flush=True,
    )
    hybrid_res, hybrid_records, posteriors = evaluate_hybrid_checkpoint(
        DEFAULT_HYBRID_CHECKPOINT,
        hybrid_ds,
        eval_ids,
        context_ids,
        device,
        keep_log_probs=use_lm,
    )
    results.append(hybrid_res)
    print(
        f"      -> Greedy D0: Success {hybrid_res.success * 100:.2f}% "
        f"(PER {hybrid_res.per * 100:.2f}%) in {hybrid_res.elapsed_s:.1f}s",
        flush=True,
    )

    display_rows: Sequence[dict] = hybrid_records
    errors_key = "errors"
    if use_lm:
        settings = load_decode_settings(DEFAULT_DECODE_SETTINGS)
        total_memory = physical_memory()
        workers = memory_safe_workers(args.workers, total_memory)
        if workers < args.workers and total_memory is not None:
            print(
                f"[run] Using {workers} instead of {args.workers} LM workers: each loads a "
                f"~1.2 GB LM and this machine has {total_memory / 1e9:.0f} GB of memory.",
                flush=True,
            )
        print(
            f"[run] Decoding Tomris-Hybrid with FineWeb 3-gram LM ({workers} workers)...",
            flush=True,
        )
        lm_res, decoded_rows = decode_hybrid_lm(
            hybrid_records,
            posteriors,
            sentences,
            DEFAULT_LM_MODEL,
            DEFAULT_OVERRIDES,
            settings,
            parameters=hybrid_res.parameters,
            workers=workers,
        )
        results.append(lm_res)
        display_rows = decoded_rows
        errors_key = "system_errors"
        print(
            f"      -> System D2: Success {lm_res.success * 100:.2f}% "
            f"(PER {lm_res.per * 100:.2f}%, WER {(lm_res.wer or 0.0) * 100:.2f}%) "
            f"in {lm_res.elapsed_s:.1f}s",
            flush=True,
        )
    elif not args.no_lm:
        skipped.append("Tomris-Hybrid D2 LM (fineweb-3gram.json.gz missing)")

    first_baseline_records: list[dict] | None = None
    baseline_records: dict[str, list[dict]] = {}
    if not args.hybrid_only:
        baseline_ds = voice.VoiceDataset(data_dir, DEFAULT_SPLITS, "voice2026-int8_80")
        for spec in DEFAULT_BASELINES:
            problem = ensure_baseline_checkpoint(spec, download=download)
            if problem is not None:
                print(f"[run] Skipping {spec.name}: {problem}", flush=True)
                skipped.append(f"{spec.name} ({problem})")
                continue
            print(f"[run] Evaluating {spec.name} on {len(eval_ids)} trials...", flush=True)
            base_res, base_records = evaluate_baseline_checkpoint(
                spec, baseline_ds, eval_ids, device
            )
            results.append(base_res)
            baseline_records[spec.name] = base_records
            if first_baseline_records is None:
                first_baseline_records = base_records
            print(
                f"      -> Success {base_res.success * 100:.2f}% "
                f"(PER {base_res.per * 100:.2f}%) in {base_res.elapsed_s:.1f}s",
                flush=True,
            )

    test_day_rows = per_day_breakdown(display_rows, errors_key=errors_key)
    day_rows = build_session_timeline(DEFAULT_SPLITS, test_day_rows)
    samples = collect_samples(
        display_rows,
        sentences,
        baseline_records=first_baseline_records,
        count=args.samples,
    )
    report_text = format_terminal_report(
        results,
        day_rows,
        samples,
        device_label=device_label,
        mode_label=mode_label,
        skipped=skipped,
    )
    print()
    print(report_text)

    args.out.mkdir(parents=True, exist_ok=True)
    prediction_paths = write_baseline_predictions(args.out, baseline_records)
    summary_path = args.out / "summary.json"
    html_path = args.out / "report.html"
    summary_payload = {
        "device": device_label,
        "mode": mode_label,
        "partial": bool(per_day),
        "n_trials": len(eval_ids),
        "results": [asdict(r) for r in sorted(results, key=lambda r: r.per)],
        "novelties": novelty_entries(results),
        "per_day": day_rows,
        "samples": samples,
        "skipped": skipped,
        "predictions": {name: path.as_posix() for name, path in prediction_paths.items()},
    }
    summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    html_path.write_text(
        render_html_report(
            results, day_rows, samples, device_label=device_label, mode_label=mode_label
        ),
        encoding="utf-8",
    )
    print(f"\n[run] Saved JSON summary: {summary_path}")
    print(f"[run] Saved HTML report : {html_path}")
    if prediction_paths:
        print(f"[run] Saved per-trial baseline predictions: {args.out / 'predictions'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
