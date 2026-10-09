# Tomris-Preview: historical 2025-recording experiment

This guide records the historical 2025-recording pilot. The main study now uses the
[2026 neural release and Tomris-Fusion methodology](model-2026-method.md).

[Verified three-seed results and limitations](tomris-2025-results.md).

Tomris-Preview is the proposed array/session-gated causal CTC decoder, previously
called ASG-CTC. Renaming does not establish scientific novelty. Priority/superiority
remain hypotheses; the legacy `asg` identifier still reads preserved checkpoints.

## Dataset release policy and frozen pilot scope

The instructor's recency requirement is **dataset publication/release in 2025 or later,
preferably 2026**. Brain-to-Text's neural files were added in the **2025-07-03** Dryad
release, so its 45 sessions qualify even when recorded earlier. The original paper
and supplementary publication in 2024 are separate from that neural release.

The completed pilot selected recordings **acquired** between **2025-01-10 and
2025-04-13**, across six T15 sessions. This is a frozen experiment scope, not a
requirement to discard older recordings from an eligible release.
All six compact files match Davut's flash
copy by SHA-256; the flash, original compact files, metadata and splits are preserved.

`scope.py` writes a separate ignored split using Davut's per-session whole-block
allocation and cross-session sentence-leakage checks: **407 train, 250 validation,
122 test, 57 excluded** eligible trials. Validation covers all six sessions rather
than the original subset's one. Whole blocks make the realized validation fraction
larger than the requested 0.15. Older rows remain for completeness but are excluded;
their neural features never enter fitting, training or evaluation.

The pipeline checks metadata dates against neural-session dates and saves permitted
sessions, date bounds and input/split hashes in checkpoints. Final comparison recovers
that scope and rejects older sessions. Normalization/vocabulary fit train only. All
approved models start from random weights; older models are not warm-started.

## Architecture and experiment

Both decoders use a session feature gain/bias, identity fallback for unseen sessions,
session dropout and a 41-class CTC head at stride one. Tomris has eight physical
array/type projections, framewise softmax group weights and residual gated causal
depthwise convolutions. The approved width-64, three-layer configuration has kernel 5,
dilations 1/2/4 and a 29-frame context (2.32 seconds at 80 ms). The GRU control uses
width 64 and two unidirectional layers. Parameter counts differ and are disclosed.

The [primary plan](../experiments/tomris-preview-2025.json) fixes dropout/session-dropout
0.2, batch 16, AdamW weight decay 0.01, clip 5, maximum 40 epochs and patience 8.
Each seed 0/1/2 tunes lr=0.001/0.003 per architecture on validation PER only. Report
all three seeds, not the best seed. Gate/scale ablations use seed 0, lr=0.001 and a
matched lr=0.001 Tomris control, even when the selected primary model uses another rate.

Known components include [TCNs](https://arxiv.org/abs/1803.01271),
[day/feature adaptation](https://arxiv.org/abs/2603.20246) and
[recurrent speech decoding](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text).
This is a targeted literature check, not exhaustive novelty proof or a first-TCN/
attention/calibration claim. The participant's device is BrainGate, not Neuralink.

## Reproduce and evaluate

```sh
uv sync --locked
uv run --frozen python -m paralysis_pipeline.scope --out artifacts/tomris-scope-2025
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/tomris-preview-2025.json --out artifacts/tomris-preview-2025
uv run --frozen python -m paralysis_pipeline.pipeline compare --selection artifacts/tomris-preview-2025/selection.json --controls tomris-preview-s0-lr0.001 --splits artifacts/tomris-scope-2025/splits.csv --out artifacts/tomris-final-2025
```

CPU works on the AMD processor. CUDA uses the separate official environment
`artifacts/.venv-gpu` and `--device cuda`; locked development/CI remain CPU. Model
modules in the standalone package require the `training` extra. See the
[historical setup guide](legacy-model-method.md) for environment details.

Atomic `last.pt` saves weights, optimizer, stopping state and CPU/CUDA RNG state,
including an initial epoch-zero state and a recoverable copy of the selected model.
It is the epoch commit: resume restores `best.pt`/history after an interrupted publish.
Resume requires unchanged plan/inputs/device. OS locks protect independent `--only`
workers and validation selection. `select` and final comparison verify summaries
against checkpoints, stopping state, history and train/validation ID digests. New
summaries pin the selected checkpoint hash; completed resume preserves that file.
`compare --selection` checks the frozen validation winners under worker locks;
`--controls` adds only registered matched controls. The ledger pins that selection,
checkpoints and identical test IDs before decoding. Final directories are never
overwritten; failed finals retain their ledger. Original format-1 experiments remain readable.

Exact resume was verified on CPU and CUDA Tomris (synthetic test, maximum weight
difference zero). Multi-layer CUDA GRU with nonzero internal dropout cannot replay
hidden cuDNN state bitwise. Pending resume is rejected: preserve that checkpoint and
restart from seed, or choose dropout=0 at the start of a future resumable CUDA GRU run.
Interrupted GRU seed-2 runs were backed up and restarted after GPU disabling.

Metrics/history/selection and per-trial JSONL carry `trial_id` for Arda's joins. PER
is corpus edit errors/reference tokens, including boundary class 40, and may exceed 1.
Greedy collapse precedes blank removal. CTC raises on infeasible alignment instead of
silently dropping trials. No word decoder/language model is present, so WER is absent.
Three-seed and session-bootstrap results do not establish clinical generalization.

## Compaction and related 2026 data

The [compaction plan](../experiments/compaction-2025.json) uses the same scope for
original float20, int8_20 and int8_80 (four-bin mean then scale-10 quantization).
GRU settings, seed 20261009, lr=0.003 and 30-epoch budget are fixed. Preprocessing is
fitted separately per train view. It is a fixed-budget, single-seed comparison,
not a convergence-matched or population-level preservation claim.

```sh
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/compaction-2025.json --out artifacts/compaction-2025
uv run --frozen python -m paralysis_pipeline.pipeline compare --runs artifacts/compaction-2025/float20 artifacts/compaction-2025/int8_20 artifacts/compaction-2025/int8_80 --data brain-to-text-25/raw --splits artifacts/tomris-scope-2025/splits.csv --out artifacts/compaction-2025-final
```

The [2026 typing registry](../datasets/related-2026/README.md) has six verified 2025
typing sessions (1,471 trials) from a 2026-01-12 release. **Only session metadata is included**;
raw typing arrays are not acquired/trained. Both date types, CC0 license, source archive
size and SHA-256 are explicit. Its task/head/schema needs a separate typing benchmark.

[Anarthric speech released in 2026](https://datadryad.org/dataset/doi:10.5061/dryad.vq83bk481)
is eligible by publication year despite its 2024 recordings. Its T17 MATLAB/block schema
needs separate feature/target conversion and a benchmark before use with the current T15 loader.
The [May-2026 voice update](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f)
adds T15 neural MATLAB data with speech timing and LPCNet targets; it also qualifies by
release year but needs a target/preprocessing adapter. The
[June-2026 cursor update](https://datadryad.org/dataset/doi:10.5061/dryad.prr4xgxzq)
has a different primary task. These sources are catalogued in the
[2026 release review](../datasets/related-2026/README.md); they were not trained in these results.

[Earlier experiments](experiment-results.md) use different subsets of the same eligible release.
Some official-val trials were scored earlier, so this benchmark is not claimed to be
untouched across the entire project history. New weights/normalization and parameter
selection use only the declared 2025 scope and validation.
