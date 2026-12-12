# Paralysis machine learning pipeline

Offline attempted-speech decoding from intracortical recordings of a participant
with paralysis and possible neuralink. The main study uses the **T15 neural-data release published on
2026-05-08**: 37 sessions and 8,489 trials. Fresh GRU, Tomris-Preview, Tomris-Fusion and
Tomris-Hybrid decoders train on these data; the publisher's pretrained voice models
are not used. This is BrainGate research data, not data from a Neuralink device. The latest model,
**Tomris-Hybrid**, reaches **93.45% test success** (system PER 6.55%, track A1); details below.

The instructor's requirement applies to **dataset publication year**, minimum 2025
and preferably 2026. The neural archive first appeared in the May 2026 Dryad version;
the associated paper is from 2025 and recordings are from 2023–2024. See the
[dataset source and preparation guide](datasets/voice2026/README.md),
[model/evaluation protocol](docs/model-2026-method.md),
[Tomris-Hybrid design](docs/tomris-hybrid-design.md),
[Tomris-Hybrid results](docs/tomris-hybrid-results.md), and
[task verification record](docs/team-verification.md).

## Main dataset and experiment

The complete 26,158,469,306-byte archive (`t15_neural_data.zip`, Dryad DOI `10.5061/dryad.2280gb64f`)
matches the pinned SHA-256 in [`datasets/voice2026/source.json`](datasets/voice2026/source.json).
Preparation imports only the released neural MATLAB features and sentence cues, builds float20,
float80, int8_20 and int8_80 views, and preserves original cue text. An independent
audit compared every source trial with all four views.

References are frozen CMUdict pronunciations derived from sentence cues, with
documented spelling/encoding corrections. They are canonical intended phonemes,
not acoustic annotations. The model has 41 CTC classes, including word boundaries.

| Partition | Whole sessions | Trials |
|---|---:|---:|
| Training | 25 | 5,118 |
| Validation | 6 | 1,496 |
| Test | 6 | 1,750 |
| Excluded sentence/pronunciation overlaps | - | 125 |

Sessions are chronological: training precedes validation, which precedes test.
Our normalization and session vocabulary fit only training. Unknown days use pooled
training statistics and an identity session adapter. The publisher's preceding
causal normalization/smoothing is disclosed in the dataset guide.

The registered 2026 experiments are:

| Plan | Purpose |
|---|---|
| [tomris-hybrid-2026.json](experiments/tomris-hybrid-2026.json) | Tomris-Hybrid (DSE, MGSM ladder, articulator-factored head, drift-calibrated blank), parameter-matched GRU control, ablations, and frozen train+val test protocol |
| [tomris-fusion-2026.json](experiments/tomris-fusion-2026.json) | Three-seed, validation-tuned Tomris-Fusion versus a GRU with similar parameter count; gate/scale ablations |
| [tomris-2026.json](experiments/tomris-2026.json) | Original causal TCN hypothesis versus width-96 GRU; gate/scale ablations |
| [compaction-2026.json](experiments/compaction-2026.json) | Fresh GRU on float20, int8_20 and int8_80 with identical trial assignments |

All **31 earlier registered 2026 baseline training runs** and the frozen **Tomris-Hybrid**
test evaluation are complete. Frozen test results (1,750 test trials; 1,450 remaining trials on
Track C\*) are:

| Model | Test PER | Test success (1 - PER) | Parameters | Protocol / Decoder |
|---|---:|---:|---:|---|
| **Tomris-Hybrid (`ft-hybrid-trainval-s0`, track A1, D2)** | **6.55%** | **93.45%** | 5,314,883 | 1 seed, train+val, lexicon + FineWeb 3-gram LM |
| **Tomris-Hybrid (`ft-hybrid-trainval-s0`, track A1, D0)** | **9.71%** | **90.29%** | 5,314,883 | 1 seed, train+val, greedy CTC |
| Tomris-Hybrid (`hybrid-s0`, track C, D2)\* | 16.20% | 83.80% | 5,314,883 | 1 seed, train-only + 50 labelled trials/test day, lexicon + FineWeb 3-gram LM |
| Tomris-Hybrid (`hybrid-s0`, track C, D0)\* | 20.24% | 79.76% | 5,314,883 | 1 seed, train-only + 50 labelled trials/test day, greedy CTC |
| Earlier baseline: GRU, width 96 (TCN control) | 48.8670% | 51.1330% | 191,785 | 3-seed mean, train-only, greedy CTC |
| Earlier baseline: GRU, width 112 (Fusion control) | 49.6530% | 50.3470% | 240,809 | 3-seed mean, train-only, greedy CTC |
| Earlier baseline: Tomris-Fusion | 50.8235% | 49.1765% | 237,201 | 3-seed mean, train-only, greedy CTC |
| Earlier baseline: Tomris-Preview | 51.3039% | 48.6961% | 181,329 | 3-seed mean, train-only, greedy CTC |

\*Track C calibrates train-only `hybrid-s0` (last training day 6 to 8 weeks before test) on the
first 50 labelled trials of each test day and evaluates on the remaining 1,450 test trials.

Same-recipe validation comparison on the 1,496 validation trials (`train`-only, isolating recipe
and architecture before `train+val` fine-tuning):

| Model | Val PER | Val success (1 - PER) | Parameters | Protocol / Decoder |
|---|---:|---:|---:|---|
| Tomris-Hybrid (`hybrid-s0`, track A1, D2) | 14.42% | 85.58% | 5,314,883 | 1 seed, train-only, lexicon + FineWeb 3-gram LM |
| **Tomris-Hybrid (`hybrid-s0`, track A1, D0)** | **18.45%** | **81.55%** | 5,314,883 | 1 seed, train-only, greedy CTC |
| **Stage-1 GRU (`s1-gru-recipe-s0`, D0)** | **21.32%** | **78.68%** | 4,585,609 | 1 seed, train-only, same Hybrid recipe (no DSE, MGSM or articulatory head), greedy CTC |

Lower PER is better (higher success = 1 - PER is better). Under the same `train`-only recipe and
greedy CTC, Tomris-Hybrid improves over the Stage-1 GRU on validation by **2.87 percentage points**
(18.45% vs. 21.32%); the parameter-matched `gru-control` (sharing DSE and the articulatory head)
registered in [`experiments/tomris-hybrid-2026.json`](experiments/tomris-hybrid-2026.json) has not
been trained yet due to single-GPU compute budget. Most of the test gain from `hybrid-s0` to
`ft-hybrid-trainval-s0` (6.55% D2 / 9.71% D0) comes from fine-tuning on validation sessions closer
to the test window plus LM decoding. For Tomris-Hybrid A1 (D2), 95% bootstrap intervals on system
PER are **6.07-7.04%** when resampling the 1,750 test trials and **3.80-9.54%** when resampling
the 6 test days (success 92.96-93.93% and 90.46-96.20%); one seed, no retraining, so these cover
test sampling only. The earlier train-only baselines do not demonstrate accuracy superiority for
Tomris-Preview or Tomris-Fusion and are retained as historical baselines rather than matched
backbone ablations. [Measured baseline results and limits](docs/tomris-2026-results.md) include all
baseline seeds, matched ablations, representation results and paired session intervals;
[Tomris-Hybrid results](docs/tomris-hybrid-results.md) record validation stages, per-day test
metrics and caveats.

### Tomris-Hybrid

[Tomris-Hybrid](docs/tomris-hybrid-design.md) (**designed and planned by Kıraç, and
implemented and trained on the `tomris-hybrid-stage1` branch by Arda**) targets
**success = 1 − corpus PER ≥ 90%** (PER ≤ 10%) on the same 1,750 test IDs. It responds
to the measured failure profile: training-day PER is ~7%, but unseen, drifting days
reach ~41–49% with rising deletions. Its four proposed mechanisms are:

1. **Day-State Encoder:** an amortized day adapter (FiLM + rank-4 group remapping),
   inferred from unlabelled features of earlier same-day trials and trained with
   coherent synthetic day transforms.
2. **Memory-Gated Scale Mixture ladder:** a causal recurrent state picks the dilated
   convolution scale frame by frame.
3. **Articulator-factored CTC head:** a fixed phoneme × feature matrix plus
   manner/place/voicing tier CTCs.
4. **Drift-calibrated blank:** the day state shifts the blank logit.

It also uses global standardization, strong seeded augmentation, EMA and
recency-weighted sampling. Decoding adds prefix beam search with a blank penalty and a
lexicon + Kneser-Ney word LM with a mandatory held-out leakage filter.
[`experiments/tomris-hybrid-2026.json`](experiments/tomris-hybrid-2026.json) registers
stage gates, a parameter-matched GRU control (5.29 M vs 5.31 M), nine ablations and
train+val final runs.

**Test result (decoded once, after the plan was frozen):** the final model
`ft-hybrid-trainval-s0` (`hybrid-s0` fine-tuned a fixed 10,000 steps on train+val)
reaches **6.55% system PER, 93.45% success** on the 1,750 test trials in track A1
(greedy PER 9.71%, WER 10.42%), with lexicon + leak-filtered FineWeb trigram LM. Track C
(50 labelled trials per day, from `hybrid-s0`) reaches 16.20% system PER (83.80%). All
settings were chosen on validation; one seed. Most of the gain over the validation-era
model comes from training on days closer to the test days. Details, per-day numbers and
caveats: [results](docs/tomris-hybrid-results.md).

**Download the trained model without training** (needs read access to this repository and
the [GitHub CLI](https://cli.github.com/)):

```sh
gh release download model-ft-hybrid-trainval-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts/tomris-hybrid-ft/ft-hybrid-trainval-s0
gh release download lm-fineweb-3gram --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts/lm
gh release download results-hybrid-test --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts
```

| Release | Contents | `best.pt` / asset SHA-256 |
|---|---|---|
| `model-ft-hybrid-trainval-s0` | final model, test A1 93.45% | `a1a14566…e6b618` |
| `lm-fineweb-3gram` | FineWeb trigram LM used for decoding | `22f50107…347f` |
| `results-hybrid-test` | test outputs; the numbers can be recomputed without a GPU | `7434323c…e7b7` |
| `models-2026-baselines` | seed-0 GRU-96, GRU-112, Tomris-Fusion and Tomris-Preview checkpoints (not retrained) used by `run` | `9b45650d…`, `b9814d27…`, `a3dfd4b8…`, `06040d19…` (`SHA256SUMS`) |
| `model-hybrid-s0`, `model-s1-gru-recipe-s0` | earlier models, kept unchanged | see [results](docs/tomris-hybrid-results.md#sharing-the-checkpoint) |

**Prepare the 2026 neural data and reproduce the test number:**

```sh
python -m paralysis_pipeline.download --dir artifacts --prepare artifacts/voice-source
```

This streams `t15_neural_data.zip` (26 GB) from Dryad to `artifacts/`, resumes an interrupted
download, and accepts it only if its size and SHA-256 match
[`source.json`](datasets/voice2026/source.json). It then runs `voice.py` with the frozen cue
corrections and fails unless the prepared files, metadata and split table equal the frozen
digests. Without `--prepare` it only downloads and verifies. Dryad's API serves files only
with an API token: create API credentials in your Dryad account and `export DRYAD_TOKEN=...`
first (the token is sent to Dryad only, never to the storage redirect). Alternatively download
`t15_neural_data.zip` in a browser from the
[dataset page](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f) into the `--dir`
folder and rerun; an archive already there is verified and reused.

Unzip `tomris-hybrid-test-outputs.zip` in the project folder first (its paths start with
`artifacts/`; it holds the frozen decoder settings), then run:

```sh
python -m paralysis_pipeline.hybrid_train evaluate --plan experiments/tomris-hybrid-2026.json --checkpoint artifacts/tomris-hybrid-ft/ft-hybrid-trainval-s0/best.pt --split test --track A1 --out artifacts/repro-test-A1 --data artifacts/voice-source/full --device cuda
python -m paralysis_pipeline.decode_eval --runs artifacts/repro-test-A1 --split test --lm-model artifacts/lm/fineweb-3gram.json.gz --settings-from artifacts/tomris-hybrid-decode/ft-proxy-holdout-fineweb/metrics.json --out artifacts/repro-decode-A1
```

`--data` points at a fresh preparation (`python -m paralysis_pipeline.download --prepare artifacts/voice-source`); its split table must equal the frozen one. Test decoding is refused until the plan's `frozen_sha256` is set and verified against the canonical plan digest.

### One-command live evaluation (`run`)

With the virtual environment synced (`uv sync --locked`), run all trained models without
retraining from the repository root on Windows, macOS, or Linux:

```sh
run                # Full 1,750-trial test split (Tomris-Hybrid A1 D0/D2 + available baselines)
run --quick        # Fast demo mode: 5 trials per test day (30 trials total)
run --no-lm        # Neural models only (skip FineWeb 3-gram LM beam search)
run --hybrid-only  # Main final model (ft-hybrid-trainval-s0) only
run latex          # Compile article/main.tex into article/main.pdf (no PyTorch or data needed)
```

`run` reads the prepared data from the plan's `datasets/voice2026/full` or, if that is absent,
from `artifacts/voice-source/full` (where the preparation command above writes); pass
`--data <prepared>/full` for any other location. `--quick` / `--per-day` results are labelled as a
partial sample and are not the official 1,750-trial test numbers. The four baseline
checkpoints are fetched from `models-2026-baselines` into the `artifacts/voice-2026-*/…/best.pt`
paths and used only if their SHA-256 matches the pinned digests (equal to the frozen comparison
ledgers); a mismatching local file is never evaluated, and skipped baselines are listed with the
reason. `run` needs PyTorch, which
`uv sync --locked` installs (for a wheel install, use the `training` extra).

If the virtual environment is not activated, invoke it via `uv run run`. `run` automatically
selects the fastest available accelerator (**NVIDIA CUDA** or **AMD ROCm** on Windows/Linux, then
**Intel oneAPI XPU** (Arc and Data Center GPUs), then **Apple Silicon MPS** on macOS M-series,
otherwise **CPU**), downloads missing GitHub Release assets (`model-ft-hybrid-trainval-s0`,
`lm-fineweb-3gram`, `models-2026-baselines`) via `gh` when needed, and prints the model comparison table, per-model
technical novelties, the 37-day chronological T15 session table (scoring unseen `test` days only
to prevent data leakage), and sample decoded sentences, while saving `artifacts/run-report/summary.json`
and `artifacts/run-report/report.html`. Each evaluated baseline's per-trial greedy records go to
`artifacts/run-report/predictions/<model>.jsonl` (for example `gru-width-96.jsonl`), ready for
`reporting --predictions`.

#### GPU backends

| `--device` | Hardware | PyTorch build | Label |
|---|---|---|---|
| `auto` (default) | best available, in the order below | any | as below |
| `cuda` | NVIDIA GPU | CUDA build | `CUDA (<GPU>)` |
| `rocm` | AMD GPU (Linux, or Windows where AMD supports it) | ROCm build (`torch.version.hip` set) | `AMD ROCm (<GPU>)` |
| `xpu` / `oneapi` | Intel Arc or Data Center GPU | build with `torch.xpu` | `Intel oneAPI XPU (<GPU>)` |
| `mps` | Apple Silicon | macOS build | `Apple Silicon MPS (Metal GPU)` |
| `cpu` | any | any | `CPU` |

ROCm builds of PyTorch drive AMD GPUs through PyTorch's `cuda` device, so `--device rocm` runs on
`cuda` with an AMD label, and `--device cuda` refuses an AMD-only environment with a hint to use
`rocm`. The default `uv sync` installs the CPU/CUDA/MPS wheels; for AMD or Intel, install the
matching PyTorch wheel (see pytorch.org) into `artifacts/.venv-gpu`. When the requested backend
(or, for `auto`, any GPU) is missing in the current environment, `run` reruns itself with that
environment's Python. A requested backend that is unavailable everywhere is reported as an
error, without a traceback. Evaluation only moves checkpoints and tensors with `.to(device)`;
it uses no CUDA-only calls, so the same code runs on all backends.

#### Building the article PDF (`run latex`)

```sh
run latex                        # article/main.tex -> article/main.pdf
run latex --clean                # also remove .aux/.bbl/.blg/.log/... afterwards
run latex --out-pdf paper.pdf    # also copy the PDF elsewhere
run latex --regenerate-figures   # rerun article/generate_figures.py first (needs artifacts/report)
```

`run latex` is dispatched before PyTorch is imported, so it works on a fresh clone without the
GPU stack or the prepared data. It uses the first TeX toolchain on `PATH`: `tectonic`, `latexmk`,
`pdflatex` + `bibtex`, or `xelatex` + `bibtex`. It checks that a non-empty PDF was produced and
prints the engine, time and size. On a TeX error it prints the `!` error lines and exits non-zero;
without any TeX installation it suggests Tectonic, TeX Live, MacTeX or MiKTeX (or Overleaf).
`run --latex` is an alias.

### Comparison tables and charts for the article (`report` / `reporting`)

```sh
uv sync --locked --extra reporting   # matplotlib for the charts
report --out artifacts/report        # or: python -m paralysis_pipeline.reporting --out artifacts/report
```

This only reads frozen outputs; nothing is trained or decoded. It takes Tomris-Hybrid A1
(`decode-A1/decoded.jsonl` and the greedy `predictions.jsonl` from the unzipped
`results-hybrid-test` release) and the three-seed baseline results from the
[audit record](docs/evidence/voice-2026-audit.json). It refuses to write anything unless every
per-trial file covers exactly the frozen 1,750 test IDs, every comparison ledger carries the same
test-ID digest, every trial joins `metadata/trials.csv`, and recomputed rates equal the released
`metrics.json`. It writes `comparison.md`/`.csv` (PER, success, WER, session- and trial-level
bootstrap 95% CIs via `intervals.py`, seed SD, parameters), `per_day.csv`, `report.json` and
`per_by_model` / `per_by_day` charts (PNG and SVG). Baseline per-day rows and intervals need
per-trial predictions, which are not in a release; they appear as separate `(seed 0)` rows so
that one seed's interval is never shown next to a three-seed mean. A full `run` (without `--quick` or
`--per-day`) writes them; pass them as
`--predictions "GRU (width 96)=artifacts/run-report/predictions/gru-width-96.jsonl"`.

Lazy `VoiceDataset` access bounds memory by batches and a file cache. The
[reproduction guide](docs/model-2026-method.md#reproduce-and-hand-off) covers a fresh
preparation directory, baseline training, validation-only selection and final comparison, while
[Tomris-Hybrid results](docs/tomris-hybrid-results.md#sharing-the-checkpoint) covers
Tomris-Hybrid checkpoints, LM assets and frozen test decoding.
Large neural arrays, weights and predictions are ignored by Git; public manifests,
metadata, split assignments and experiment plans are versioned.

## Team responsibilities

| Team member | Responsibility | Modules / Deliverables | Status |
|---|---|---|---|
| **Kıraç** | **Team lead**, core model & pipeline engineering, **Tomris-Hybrid architecture design & experiment plan**, one-command live runner (`run`), repository-wide PR audits & merge reviews, bug fixes, E2E verification, and **lead author of the LaTeX article draft** | `model.py`, `train.py`, `evaluate.py`, `pipeline.py`, `run.py`, Tomris-Hybrid design & plan (`docs/tomris-hybrid-design.md`, `experiments/tomris-hybrid-2026.json`), PR audit & review fixes (`hybrid_train.py`, `decode_eval.py`, `lm_text.py`, `run.py`), `tests/test_rescore.py`, `tests/test_hybrid_e2e.py`, `tests/test_run.py`; `article/` (`main.tex`, `references.bib`, `generate_figures.py`) | Completed; [verification](docs/team-verification.md); article draft in review |
| **Arda** | **Tomris-Hybrid branch implementation & GPU training** (following Kıraç's design and plan), LM build, frozen test decoding, releases, plus CI maintenance | `hybrid.py`, `hybrid_train.py`, `hybrid_calibrate.py`, `articulatory.py`, `augment.py`, `decode.py`, `decode_eval.py`, `lm_text.py`, `rescore.py`, `docs/tomris-hybrid-results.md`, GitHub Releases; `.github/workflows/ci.yml` | Tomris-Hybrid branch & test release completed |
| **Davut** | Dataset discovery, preparation, splitting and validation; **legacy 2025 cleanup, 2026 downloader update, Tomris-Hybrid bootstrap CIs, all-model presentation comparison verification, article reporting module, and `run` GPU backends and article build** | `voice.py`, `data.py`, `preprocessing.py`, `split.py`, `dataset.py`, `download.py`, `intervals.py`, `reporting.py` (`report` / `reporting` CLI); `run.py` AMD ROCm / Intel XPU support and `run latex` | Completed (2026 dataset with heavy additions from Kıraç); [verification](docs/team-verification.md#legacy-cleanup-and-all-model-comparison-check-2026-11-27) |

### Kıraç (Team Lead): architecture design, core models, pipeline, PR audits and verification

- [x] Implement fresh GRU, Tomris-Preview and Tomris-Fusion decoders for real 2026-release data.
- [x] Register three seeds and equal learning-rate budgets; choose checkpoints and rates using validation corpus PER only.
- [x] Implement greedy CTC, substitution/insertion/deletion counts, trial-level JSONL and paired session bootstraps.
- [x] Integrate train-only normalization, stable session indices, lazy views and identical comparison IDs.
- [x] Validate causal masking, padding, gradients and known-signal learning for each architecture.
- [x] Protect completed state, frozen selection and checkpoint hashes with worker locks and durable checkpoints.
- [x] Verify bitwise-identical CUDA interrupted-run recovery for GRU, Tomris and Fusion.
- [x] Train controlled gate/scale ablations and register matched full controls; compare representations at one fixed budget.
- [x] Freeze and evaluate 21 checkpoints on identical test IDs; independently verify all 36,750 saved prediction records and paired intervals.
- [x] Design the **Tomris-Hybrid** architecture (DSE, MGSM ladder, articulator-factored head, drift-calibrated blank) and its registered experimental/ablation plan.
- [x] Lead and audit all repository pull requests and merges, including PR #26 fixes (`masked_ctc` NaN gradients, canonical `frozen_sha256` verification, ensemble `neural_per`, `lm_text` lexicon digest, and unit/E2E CLI tests in `test_rescore.py` and `test_hybrid_e2e.py`) and follow-up review fixes across feature PRs.
- [x] Write the first LaTeX article draft (`article/`) from the team's methodology and verified results.
- [x] Implement the cross-platform one-command live evaluation CLI (`run` / `paralysis_pipeline.run`) with automatic CUDA / Apple Silicon MPS / CPU selection, release asset auto-download, per-model architectural novelty breakdown, 37-day chronological session timeline (leak-free test-only scoring), terminal + HTML/JSON reporting, and unit tests (`tests/test_run.py`).

### Arda: Tomris-Hybrid implementation, training and releases

- [x] Implement the `tomris-hybrid-stage1` branch (`hybrid.py`, `hybrid_train.py`, `hybrid_calibrate.py`, `articulatory.py`, `augment.py`, `decode.py`, `decode_eval.py`, `lm_text.py`, `rescore.py`) following Kıraç's Tomris-Hybrid design and plan.
- [x] Train `s1-gru-recipe-s0`, `hybrid-s0`, proxy fine-tune runs, and the final `ft-hybrid-trainval-s0` model on GPU.
- [x] Build the leak-filtered FineWeb 3-gram LM (`lm-fineweb-3gram`) and run the single frozen test decoding for tracks A1 (**93.45% success / 6.55% system PER**) and C (83.80%).
- [x] Publish trained checkpoints, LM, and test outputs on GitHub Releases and record the results log (`docs/tomris-hybrid-results.md`).
- [ ] Maintain the existing CI workflow and keep documented verification commands up to date.

### Davut: dataset, legacy cleanup and pipeline updates

Completed dataset & preprocessing work (with heavy additions from Kıraç):

- [x] Select an eligible 2026 neural-data release and document publisher version, first-release date, CC0 license, size, hash and limitations.
- [x] Verify the complete source archive before conversion; never load published model weights.
- [x] Validate MATLAB participant/session/bin metadata, feature shapes and cue alignment; preserve source text and freeze pronunciation rules.
- [x] Prepare four representations directly from the same original 10 ms float arrays, with clipping and CTC feasibility recorded.
- [x] Define chronological whole-session train/validation/test partitions and remove sentence/pronunciation overlap.
- [x] Fit pipeline normalization and session vocabulary on training trials only.
- [x] Provide bounded, split-aware loading and reject malformed schemas, inconsistent identities and changed input/split hashes.
- [x] Cross-check all 8,489 trials and all four feature views independently against source MATLAB arrays.
- [x] Cover acquisition, loading, preprocessing, splitting and 2026 integration with behavioral tests.

Completed cleanup and update tasks (keep all 2026 models, including GRU, Tomris-Preview, Tomris-Fusion and Tomris-Hybrid, working for presentation comparisons):

- [x] **Remove legacy 2025 (`b2t25`) dataset and unused modules:**
  - Delete `datasets/b2t25/` (and `datasets/related-2026/` if no longer needed for the article).
  - Delete 2025-only modules and their tests: `download.py` (`test_download.py`, `test_download_live.py`), `build.py` (`test_build.py`), `raw.py` (`test_raw.py`), `supplementary.py` (`test_supplementary.py`), `scope.py` (`test_scope.py`), and optionally `related.py` (`test_related.py`). **Keep `representations.py`**, as it is imported by `pipeline.py` for the 2026 baseline models.
  - Remove legacy 2025 experiment plans: `experiments/standard.json`, `compaction.json`, `compaction-2025.json`, `raw-source.json`, `tomris-preview-2025.json`.
  - Update the single `b2t25` reference in `tests/test_dataset.py` to use `voice2026` or a synthetic fixture.
- [x] **Update dataset download tooling for `voice2026`:**
  - Replace the legacy `b2t25` GitHub-release downloader with a verified Dryad download + SHA-256 check + `voice.py` preparation command for `t15_neural_data.zip` (`datasets/voice2026/source.json`), with unit tests.
- [x] **Add single-seed 95% bootstrap confidence intervals for Tomris-Hybrid (no retraining):**
  - Compute trial-level (1,750 test trials) and session-level (6 test days) 95% bootstrap confidence intervals from Tomris-Hybrid `results-hybrid-test` (`decoded.jsonl`) and record them in `README.md` and `docs/tomris-hybrid-results.md`.
- [x] **Verify presentation comparison outputs:** (test-ID and token equality checked from frozen ledgers; see [verification](docs/team-verification.md#legacy-cleanup-and-all-model-comparison-check-2026-11-27))
  - Confirm that the earlier 2026 models (GRU, Tomris-Preview, Tomris-Fusion) and Tomris-Hybrid can all be evaluated cleanly on the same `voice2026` test split and produce a unified comparison summary table.
- [x] **Pass full CI after cleanup:**
  - Ensure `uv run --frozen ruff check .`, `uv run --frozen ruff format --check .`, `uv run --frozen pytest --cov` (≥ 90% branch coverage), and `uv build --no-sources` all pass, then open a PR into `main`.

Reporting and `run` follow-ups:

- [x] Implement the reporting module (`reporting.py`, `report` / `reporting` CLI) that reads evaluation outputs for GRU, Tomris-Preview, Tomris-Fusion and Tomris-Hybrid and generates model comparison tables and charts for the article, with focused tests (#32); baseline per-trial predictions from `run` give separate seed-0 rows and per-day columns.
- [x] Fetch and SHA-256-verify the baseline checkpoints in `run` (#34) and verify `run` end to end on the real 2026 archive (all models within 0–3 errors of the frozen records).
- [x] Add AMD ROCm (#41) and Intel oneAPI / XPU (#42) device support to `run`.
- [x] Add `run latex` to compile `article/main.tex` into `article/main.pdf` (#44).

## Reporting handoff

| Reporting input | Location |
|---|---|
| Main source, license, feature layout and label rules | `datasets/voice2026/README.md`, `manifest.json`, `source.json`, `cue-corrections.json` |
| Trial identity, source cue, canonical cue, session and implant day | `datasets/voice2026/metadata/trials.csv` |
| Frozen assignments | `datasets/voice2026/splits/splits.csv` |
| Model settings and evaluation contract | `experiments/*2026.json`, `docs/model-2026-method.md`, `docs/tomris-hybrid-design.md` |
| Measured results | `docs/tomris-2026-results.md`, `docs/tomris-hybrid-results.md` |
| Local experiment evidence | `artifacts/voice-2026-{primary,fusion,compaction}/`, `artifacts/tomris-hybrid*` |

Evaluation JSONL (`predictions.jsonl` and Tomris-Hybrid `decoded.jsonl`) carries `trial_id`,
session, reference, hypothesis and edit counts, so reporting scripts can join predictions to
metadata. Checkpoint hashes, selection hashes, Tomris-Hybrid `frozen_sha256` digests and test
membership are frozen in each comparison ledger and release archive (`results-hybrid-test`).

### Shared agreements

- Each member writes tests for their own modules.
- Agree on module inputs and outputs before implementation.
- Use reproducible experiment settings and recorded random seeds.
- Keep test data separate from training and parameter tuning.
- Reporting uses the outputs produced by the evaluation module.
- Submit changes through pull requests; merge manually after CI passes.
- The article is shared work: Kıraç leads the LaTeX draft, and **editing and review are shared by
  Kıraç, Arda and Davut**. Edit `article/main.tex` (never the generated PDF), rebuild with
  `run latex`, and describe each change in the pull request.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync --locked
uv run --frozen pytest --cov --cov-report=term-missing
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv build --no-sources
```

Python 3.14 is the development default and the supported runtime; CI tests Python 3.14.
Dependencies are pinned in `uv.lock`. Add dependencies with `uv add` (or
`uv add --dev`) and commit both `pyproject.toml` and `uv.lock`.

On exFAT/FAT external drives, macOS creates `._*` files that break virtual environments.
Keep the environment on an internal disk with
`export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/paralysis-pipeline`. The `._*` files are
git-ignored.

Use `src/paralysis_pipeline/` for application code and `tests/` for tests.
The initial test verifies the installed distribution can expose its public package
and version. CI repeats it against the built wheel in an isolated environment and
against a wheel rebuilt from the source distribution.

As pipeline components are implemented, add behavioral tests for input schema and
missing values, train/test separation and leakage, preprocessing fitted on training
data only, seeded reproducibility, and evaluation metrics. Use small synthetic
fixtures; do not require downloading private datasets or running full training in
the default suite. The 90% branch coverage requirement is an infrastructure gate;
initial smoke-test coverage does not establish model correctness.

## CI and delivery

Every PR targeting `main` and every push to `main` runs:

1. Ruff lint and format checks with a locked dependency installation.
2. Pytest on Python 3.14, with at least 90% branch coverage.
3. Wheel and source distribution builds plus isolated installation smoke tests.
4. A single required `CI` check that fails if any validation job fails or is skipped.

Reports and package artifacts are retained for 14 days. No path filters skip the
required workflow. Actions are pinned to commit SHAs; Dependabot checks Python and
Action dependencies weekly.

Pushes and merges to `main` do not publish GitHub Releases automatically. To publish
the validated wheel, source archive, and SHA-256 checksums as a GitHub prerelease,
trigger the `CI/CD` workflow manually (`workflow_dispatch`) on `main` with
`publish_release` enabled. Versions are generated from the stable project version and
the workflow run number, for example `0.1.0.dev12` / `v0.1.0.dev12`. Keep the version
in `pyproject.toml` a stable base version. Re-running a workflow reuses its release tag.
PRs and automatic pushes never publish releases. No extra release secret is needed;
only the release job receives `contents: write`.

Delivery currently means publishing Python package artifacts to GitHub Releases.
Application/server deployment can be added when a runtime and destination exist.

## Pull requests and main protection

Create a feature branch, commit your changes, push it, and open a PR using the
repository template. `main` requires:

- A PR; approving reviews and approval by another person are not required.
- Passing `CI` from GitHub Actions, with the branch up to date with `main`.
- Resolved review conversations. Both merge commits and squash merges are allowed;
  choose either method when merging a PR.
- No direct pushes, force pushes, or branch deletion, including by administrators;
  no bypass actors are configured.

Auto-merge is disabled. After the required checks pass, merge the PR manually using
either a merge commit or a squash merge. Merged feature branches are deleted
automatically.

The desired GitHub ruleset is tracked in `.github/main-ruleset.json`. This file is a
configuration record; GitHub enforces the remote rule, not the file itself. To create
the rule on a new repository with an authenticated administrator account:

```sh
gh api --method POST repos/OWNER/REPO/rulesets --input .github/main-ruleset.json
```

For an existing ruleset use `PUT repos/OWNER/REPO/rulesets/RULESET_ID` instead of
creating a duplicate. Repository administrators can still change GitHub settings;
the configured rule gives them no push bypass while active.
