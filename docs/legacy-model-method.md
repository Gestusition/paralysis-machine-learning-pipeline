# Historical ASG-CTC guide

This records earlier Brain-to-Text experiments. The main study now uses the
[2026 T15 neural release and Tomris-Fusion protocol](model-2026-method.md).
Settings and claims below apply to the historical experiment.

## Research question and proposed contribution

Does an array-aware, session-adapted, stride-one temporal decoder improve phoneme
decoding compared with a freshly trained recurrent control on the team's splits?

**ASG-CTC (Array and Session Gated CTC)** is our proposed research candidate. It combines
the known implanted-array structure with frame-dependent group weights, a session
adapter that has an explicit unseen-day fallback, and causal multiscale convolutions
without further reducing the 80 ms temporal resolution. This implementation is new to
this project. Scientific priority for the combination, superiority, and clinical benefit
are hypotheses to assess, not established facts or state-of-the-art claims.

| Component | GRU control | ASG-CTC |
|---|---|---|
| Train-only preprocessing | SessionStandardizer | Same |
| Session adaptation | Per-feature gain and bias, identity initialization | Same |
| Unseen session | Fixed identity adapter; session dropout trains the shared encoder on this path | Same |
| Neural projection | Dense 512 → hidden | Eight independent 64 → hidden/8 projections |
| Array/type fusion | Dense projection | Framewise softmax gates across the eight projected groups |
| Temporal encoder | Unidirectional GRU | Residual, gated, depthwise causal convolutions |
| Temporal stride | 1 | 1 |
| Targets / inference | 41 CTC classes; greedy collapse | Same |

The eight groups are the four arrays for threshold crossings followed by the four
arrays for spike-band power, in `data.feature_layout()` order. The adapter is
`x * (1 + 0.1*tanh(gain_day)) + bias_day`; its unseen-day embedding is fixed at zero.
During training, whole-trial session indices are independently replaced by the unseen
index with probability 0.2. Neither vocabulary nor normalization is fitted on held-out
sessions.

For hidden width H, each group projects 64 features to H/8. A learned `H → 8` map gives
framewise gates `8 * softmax(g)`, with no summary over future or padded frames. Each
temporal block uses LayerNorm, a kernel-5 depthwise convolution with left-only padding,
a `H → 2H` tanh/sigmoid gate and a residual projection. Default dilations 1, 2, 4, 8
give a 61-frame receptive field (4.88 seconds at 80 ms). Causality tests check that future
and padded inputs cannot affect earlier logits. This is an offline evaluation of a
causal encoder, not a deployed streaming decoder or measured end-to-end latency.

The models have different parameter counts, which the run summaries disclose. Thus this
is a practical architecture comparison, not a parameter-matched attribution study.
The `no-gates` and `single-scale` runs ablate group weighting and temporal dilations.
`TrainConfig.consistency_weight` optionally adds a detached-teacher KL consistency loss
under Gaussian feature noise, masked to real timesteps. It is disabled in the primary
comparison; its effect is not claimed to be measured.

## Relation to prior work

| Primary source | Established ingredient | Difference / claim boundary here |
|---|---|---|
| [Card et al. and reference implementation](https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text) | Intracortical speech decoding and a pretrained recurrent reference | Our GRU is a smaller, freshly trained control; it is not an exact reproduction or the provided checkpoint |
| [Bai, Kolter and Koltun, 2018](https://arxiv.org/abs/1803.01271) | Causal dilated residual temporal convolution | TCNs are not new; our candidate adds array/type grouping and framewise fusion for this input layout |
| [Olak, Boccato and Ferrante, 2026](https://arxiv.org/abs/2603.20246) | Day adaptation and feature-wise calibration for intracortical speech | Session adaptation is not new; our identity fallback and dropout are a smaller design, without the multitask Transformer or word decoder |
| [Cut, Stitch, Adapt, MICCAI 2026](https://papers.miccai.org/miccai-2026/0235-Paper5367.html) | Data efficiency and low-calibration speech BCI research | We do not claim the first calibration method or compare published scores across different splits |

This is a targeted literature check, not an exhaustive novelty search. Published
numbers on other splits or other decoding pipelines are context, not direct baselines.
The data is BrainGate T15, not Neuralink recordings.

## Reproduce training and tuning

From the repository root, with the existing `datasets/b2t25/full` installation:

```sh
uv sync --locked
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/standard
```

The plan fixes the standard split, seed 0, two learning rates per architecture, width
128, four temporal layers, batch size 24, up to 24 epochs and patience 5. AdamW uses
weight decay 0.01 and gradient clipping at 5. The same train/val trials and optimizer
step budgets apply to the two architectures. The two ablations use learning rate
0.001; they are fixed-setting controls, not independently tuned competitors.

The training command never reads test neural features. Split validation reads metadata
and hashes input files; hashes do not inspect test labels or predictions. Checkpoints
are selected by validation corpus PER, with training loss as a deterministic tie-break.
`selection.json` selects one learning-rate configuration per architecture using
validation PER only. The plan, train/val ID hashes, input SHA-256 digests, environment,
metrics, fitted normalization, and session vocabulary accompany the weights.

After an interruption, use exactly the same plan, data, output directory and device:

```sh
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/standard --resume
```

`last.pt` atomically saves each completed epoch's model, AdamW state, early-stopping
state and CPU/CUDA RNG state. An interrupted epoch is replayed from its beginning.
The CPU integration test verifies exact weights against uninterrupted training. Changed
configurations or inputs are rejected. Resume cannot recover optimizer state from older
`best.pt`-only checkpoints.

Independent processes can execute disjoint registered runs in an existing experiment:

```sh
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/standard --resume --only asg-lr0.001
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/standard --resume --only asg-lr0.003
uv run --frozen python -m paralysis_pipeline.pipeline select --config experiments/standard.json --out artifacts/standard
```

Use the same device as the saved run (add `--device cuda` for CUDA workers). Each
worker reads the unchanged saved plan and writes only its registered run directory.
An OS-backed file lock rejects simultaneous writers for the same run and releases on
process termination. Workers leave global selection pending. Run `select` after all
workers finish: it rejects missing results, changed plans, inconsistent checkpoint
metrics/configurations or mismatched split membership before publishing validation-only
selection. The ordinary sequential command performs this collection automatically.

Default uv installation uses the official CPU index (PyPI on macOS).
The development group includes PyTorch for model tests. Standalone package users who
need the model modules should install the `training` extra; core dataset/package users
do not need a deep-learning runtime. For example, use `uv sync --locked --no-dev --extra training`
for a training-only project environment.

GPU experiments can use a separate environment, keeping the locked CPU development
environment intact:

```sh
uv venv artifacts/.venv-gpu --python 3.14
uv pip install --python artifacts/.venv-gpu/Scripts/python.exe --index-strategy unsafe-best-match --index https://download.pytorch.org/whl/cu128 torch==2.10.0+cu128 numpy h5py scipy cmudict "filelock>=4,<5"
uv pip install --python artifacts/.venv-gpu/Scripts/python.exe --no-deps -e .
artifacts/.venv-gpu/Scripts/python.exe -m paralysis_pipeline.pipeline train --config experiments/standard.json --out artifacts/standard --device cuda
```

Use the matching `bin/python` paths on Linux. PyTorch's official CUDA package and PyPI
are the only package sources in that command. CUDA training uses deterministic model
operations and CPU CTC with autograd back to the GPU. Identical seeds are not a promise
of bitwise agreement across hardware, PyTorch builds, or operating systems.

## Final evaluation and Arda's reporting interface

Freeze the validation-selected run directories before opening the test set:

```sh
uv run --frozen python -m paralysis_pipeline.pipeline compare --runs artifacts/standard/gru-lr0.001 artifacts/standard/asg-lr0.001 artifacts/standard/no-gates artifacts/standard/single-scale --out artifacts/final
```

The learning-rate names above are examples; use `selection.json`, not test performance,
to select them. The command checks that every checkpoint matches the current input
digests, split table, metadata and train/val membership. It writes `comparison.json`
with checkpoint hashes and the fixed test IDs **before** loading any test features,
then evaluates every model on exactly those IDs. Existing final output directories are
never overwritten. A failed final keeps its `started` ledger and partial outputs; do
not silently retry or interpret partial results as a completed comparison. This guard
prevents accidental reruns in the same directory, not deliberate test reuse elsewhere.
Final comparison requires completed-run summaries and holds the same run locks while
loading, hashing and evaluating checkpoints. It rejects active training writers before
any test feature access, preventing checkpoint changes between the frozen hash and the
actual decoded weights.

Each model produces:

| Artifact | Contract |
|---|---|
| `metrics.json` | Corpus PER `(substitutions + insertions + deletions) / reference_tokens`, counts, model configuration, selected epoch, split, input provenance and test ID digest |
| `predictions.jsonl` | One record per `trial_id`, with `session`, `bin_ms`, reference/hypothesis class IDs, reference length and edit counts |
| `comparison.json` | Frozen checkpoint digests, test IDs, protocol and completion status |

`comparison.json` also reports paired PER differences against the first supplied run,
with a seeded 2,000-resample percentile 95% interval. Bootstrap sampling uses whole
sessions, preserving within-session trial dependence. Negative differences favor the
candidate. This describes session-sampling uncertainty for T15; it does not estimate
between-participant variability or establish clinical generalization. The compaction
pilot has only two sessions with eligible test trials and especially limited independent
sampling units. See [measured evidence](experiment-results.md) for exact counts and limits.

PER includes class 40 (word boundary) and can exceed 1 with insertions. It is a
reference-token-weighted corpus metric, not an unweighted mean of sentence PERs.
Class 0 is blank; repeated predictions collapse before blanks are removed. CTC loss
checks the extra blank frames required by adjacent repeated targets and rejects
infeasible trials instead of silently zeroing their losses. No trials are dropped.
There is no word decoder or language model, so WER is intentionally not reported.
Arda can join predictions to `metadata/trials.csv` using `trial_id` without changing
this interface. Article writing, charts and `reporting.py` remain Arda's scope.

For chronological zero-shot experiments, set `protocol` to `chronological` in a new
plan and use a fresh output. Training and selection use only the earlier train/val
partitions. The dedicated unseen-day adapter and pooled train-only normalization
handle future test sessions; calibration trials are never used automatically. This
does not implement or claim a measured few-shot recalibration experiment.

## Controlled compaction experiment

The original float archive is needed only for this experiment; the ordinary model
workflow uses the already-installed compact dataset. Pinned source metadata is in
`experiments/raw-source.json`. Dryad API downloads can require authentication (401),
and direct command-line requests to the public download link can encounter its browser
validation (403). Use the official dataset page's file link in a normal browser; it
performs the site's validation and redirects to a temporary signed S3 download. Do
not commit that expiring URL or browser cookies. Verify the archive's published size
and SHA-256 before extraction; never substitute dequantized int8 for original floats.

The compaction plan uses the three existing mini sessions and their existing standard
train/val/test assignments, independently of the full-data architecture experiment.
Every view reads the same original raw trial lazily:

1. `float20`: original 20 ms float features, with no extra quantization.
2. `int8_20`: clip/round at scale 10, then dequantize at 20 ms.
3. `int8_80`: average groups of four original float bins (including the final partial
   group), then the same quantization/dequantization used in the released compact set.

The first contrast isolates quantization; the second contrasts the released compact
representation with int8 at the original resolution. With identical frame-based
architectures, 20 ms and 80 ms necessarily provide different durations of temporal
context per frame; this experiment measures that complete pipeline effect rather than
claiming to hold physical receptive field duration constant. Preprocessing is fitted
separately to train only for each representation. Model, seed, optimizer settings and
epoch budget are held constant. Selection still uses validation only. Final decoding
checks identical test IDs across representations. Results on this development subset
cannot establish accuracy preservation across all 45 sessions or other participants.

After downloading the source archive through the official browser flow:

```sh
uv run --frozen python -m paralysis_pipeline.raw --archive brain-to-text-25/t15_copyTask_neuralData.zip --out brain-to-text-25/raw
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/compaction.json --out artifacts/compaction
uv run --frozen python -m paralysis_pipeline.pipeline compare --runs artifacts/compaction/float20 artifacts/compaction/int8_20 artifacts/compaction/int8_80 --data brain-to-text-25/raw --sessions t15.2023.08.13 t15.2024.03.08 t15.2025.03.14 --out artifacts/compaction-final
```

The preparation command verifies the pinned archive before writing any output. It
extracts only labelled train/val HDF5 files into a fresh directory; it does not rebuild
or replace `datasets/b2t25/full`. Model weights, raw files and generated predictions
remain in git-ignored directories.

Existing `artifacts/pr9-validation/review-gru.pt` is preserved. Its recorded scope is a
review-only 15-epoch GRU sanity check on 474 train and 96 validation trials, with no
test evaluation. Its earlier preprocessing/checkpoint interface and mini scope do not
make it a substitute for the clean full-data baseline or the controlled float study.
