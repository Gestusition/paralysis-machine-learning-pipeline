# Paralysis machine learning pipeline

Offline attempted-speech decoding from intracortical recordings of a participant
with paralysis and possible neuralink. The main study uses the **T15 neural-data release published on
2026-05-08**: 37 sessions and 8,489 trials. Fresh GRU, Tomris-Preview and
Tomris-Fusion decoders train on these data; the publisher's pretrained voice models
are not used. This is BrainGate research data, not data from a Neuralink device. The latest model, **Tomris-Hybrid**, reaches **93.45% test success** (system PER 6.55%, track A1). Model, files and instructions: [release `tomris-hybrid-final`](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/tomris-hybrid-final); details below.

The instructor's requirement applies to **dataset publication year**, minimum 2025
and preferably 2026. The neural archive first appeared in the May 2026 Dryad version;
the associated paper is from 2025 and recordings are from 2023–2024. See the
[dataset source and preparation guide](datasets/voice2026/README.md),
[model/evaluation protocol](docs/model-2026-method.md), and
[task verification record](docs/team-verification.md).

## Main dataset and experiment

The complete 26,158,469,306-byte archive matches the pinned SHA-256. Preparation
imports only the released neural MATLAB features and sentence cues, builds float20,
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
| Excluded sentence/pronunciation overlaps | — | 125 |

Sessions are chronological: training precedes validation, which precedes test.
Our normalization and session vocabulary fit only training. Unknown days use pooled
training statistics and an identity session adapter. The publisher's preceding
causal normalization/smoothing is disclosed in the dataset guide.

The registered experiments are:

| Plan | Purpose |
|---|---|
| [tomris-fusion-2026.json](experiments/tomris-fusion-2026.json) | Three-seed, validation-tuned Tomris-Fusion versus a GRU with similar parameter count; gate/scale ablations |
| [tomris-2026.json](experiments/tomris-2026.json) | Original causal TCN hypothesis versus width-96 GRU; gate/scale ablations |
| [compaction-2026.json](experiments/compaction-2026.json) | Fresh GRU on float20, int8_20 and int8_80 with identical trial assignments |

All **31 registered training runs** are complete. Validation-tuned three-seed means
on the same test set are:

| Model | Mean test PER | Parameters |
|---|---:|---:|
| GRU, width 112 (Fusion control) | 49.6530% | 240,809 |
| Tomris-Fusion | 50.8235% | 237,201 |
| GRU, width 96 (TCN control) | 48.8670% | 191,785 |
| Tomris-Preview | 51.3039% | 181,329 |

Lower PER is better. These comparisons do not demonstrate accuracy superiority
for Tomris. [Measured results and limits](docs/tomris-2026-results.md) include
all seeds, matched ablations, representation results and paired session intervals.

### Tomris-Hybrid

**New team member?** Start with the step-by-step Windows setup guide
[docs/tomris-hybrid-kurulum.md](docs/tomris-hybrid-kurulum.md) (Turkish): what to install,
which data file to download, how to prepare it and where the trained models are.

[Tomris-Hybrid](docs/tomris-hybrid-design.md) targets **success = 1 − corpus PER ≥ 90%**
(PER ≤ 10%) on the same 1,750 test IDs. It responds to the measured failure profile:
training-day PER is ~7%, but unseen, drifting days reach ~41–49% with rising deletions.
Its four proposed mechanisms are:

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

**Everything in one place:** the release page
[`tomris-hybrid-final`](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/tomris-hybrid-final)
(Releases → Latest on the repository front page) holds the final model, the LM, the test
outputs and step-by-step instructions in Turkish.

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
| `model-hybrid-s0`, `model-s1-gru-recipe-s0` | earlier models, kept unchanged | see [results](docs/tomris-hybrid-results.md#sharing-the-checkpoint) |

Reproduce the test number from the downloaded model (needs the prepared data,
see the [setup guide](docs/tomris-hybrid-kurulum.md)); unzip `tomris-hybrid-test-outputs.zip`
in the project folder first (its paths start with `artifacts/`); it holds the frozen decoder settings:

```sh
python -m paralysis_pipeline.hybrid_train evaluate --plan experiments/tomris-hybrid-2026.json --checkpoint artifacts/tomris-hybrid-ft/ft-hybrid-trainval-s0/best.pt --split test --track A1 --out artifacts/repro-test-A1 --data artifacts/voice-source/full --device cuda
python -m paralysis_pipeline.decode_eval --runs artifacts/repro-test-A1 --split test --lm-model artifacts/lm/fineweb-3gram.json.gz --settings-from artifacts/tomris-hybrid-decode/ft-proxy-holdout-fineweb/metrics.json --out artifacts/repro-decode-A1
```

`--data` points at a fresh preparation (`python -m paralysis_pipeline.voice --out artifacts/voice-source ...`); its split table must equal the frozen one. Test decoding is refused until the plan's `frozen_sha256` is set.

Lazy `VoiceDataset` access bounds memory by batches and a file cache. The
[reproduction guide](docs/model-2026-method.md#reproduce-and-hand-off) covers a fresh
preparation directory, training, validation-only selection and final comparison.
Large neural arrays, weights and predictions are ignored by Git; public manifests,
metadata, split assignments and experiment plans are versioned.

## Team responsibilities

| Team member | Responsibility | Modules | Status |
|---|---|---|---|
| **Kıraç** | Model development, evaluation and pipeline integration | `model.py`, `train.py`, `evaluate.py`, `pipeline.py` | Completed; [verification](docs/team-verification.md) |
| **Davut** | Dataset discovery, preparation, splitting and validation | `voice.py`, `data.py`, `preprocessing.py`, `split.py`, `dataset.py`, `download.py` | Completed with heavily Kıraç's additions; 2026 source integrated and independently audited; [dataset guide](datasets/voice2026/README.md) |
| **Arda** | Article writing, a small results-reporting module and existing CI maintenance | `reporting.py`, `.github/workflows/ci.yml` | Open |

### Kıraç: models and pipeline

- [x] Implement fresh GRU, Tomris-Preview and Tomris-Fusion decoders for real 2026-release data.
- [x] Register three seeds and equal learning-rate budgets; choose checkpoints and rates using validation corpus PER only.
- [x] Implement greedy CTC, substitution/insertion/deletion counts, trial-level JSONL and paired session bootstraps.
- [x] Integrate train-only normalization, stable session indices, lazy views and identical comparison IDs.
- [x] Validate causal masking, padding, gradients and known-signal learning for each architecture.
- [x] Protect completed state, frozen selection and checkpoint hashes with worker locks and durable checkpoints.
- [x] Verify bitwise-identical CUDA interrupted-run recovery for GRU, Tomris and Fusion.
- [x] Train controlled gate/scale ablations and register matched full controls; compare representations at one fixed budget.
- [x] Freeze and evaluate 21 checkpoints on identical test IDs; independently verify all 36,750 saved prediction records and paired intervals.

Tomris-Fusion combines physical array/type weighting, session adaptation, causal
multiscale convolution and a unidirectional GRU memory layer. The control has 240,809
parameters versus Fusion's 237,201. These are known components; scientific novelty,
superiority and clinical benefits require evidence beyond an architecture name.

### Davut: dataset and preprocessing

- [x] Select an eligible 2026 neural-data release and document publisher version, first-release date, CC0 license, size, hash and limitations.
- [x] Verify the complete source archive before conversion; never load published model weights.
- [x] Validate MATLAB participant/session/bin metadata, feature shapes and cue alignment; preserve source text and freeze pronunciation rules.
- [x] Prepare four representations directly from the same original 10 ms float arrays, with clipping and CTC feasibility recorded.
- [x] Define chronological whole-session train/validation/test partitions and remove sentence/pronunciation overlap.
- [x] Fit pipeline normalization and session vocabulary on training trials only.
- [x] Provide bounded, split-aware loading and reject malformed schemas, inconsistent identities and changed input/split hashes.
- [x] Cross-check all 8,489 trials and all four feature views independently against source MATLAB arrays.
- [x] Cover acquisition, loading, preprocessing, splitting and 2026 integration with behavioral tests.
- [x] Preserve and audit the earlier 45-session Brain-to-Text release and checksum-verified supplementary conversions.

## Earlier evidence and reporting handoff

The [Brain-to-Text '25 data](datasets/b2t25/README.md),
[2025-recording pilot](docs/tomris-2025-results.md), and
[earlier development experiment](docs/experiment-results.md) remain historical
evidence under their original scopes. Their inputs, splits and completed artifacts
are preserved. Published baseline numbers and patient-use supplementary tables
describe their source studies; they do not measure this decoder's clinical benefit.
The [2026 source review](datasets/related-2026/README.md) distinguishes the trained
T15 source from the untrained T17 alternative.

| Reporting input | Location |
|---|---|
| Main source, license, feature layout and label rules | `datasets/voice2026/README.md`, `manifest.json`, `source.json`, `cue-corrections.json` |
| Trial identity, source cue, canonical cue, session and implant day | `datasets/voice2026/metadata/trials.csv` |
| Frozen assignments | `datasets/voice2026/splits/splits.csv` |
| Model settings and evaluation contract | `experiments/*2026.json`, `docs/model-2026-method.md` |
| Local experiment evidence | `artifacts/voice-2026-{primary,fusion,compaction}/` and corresponding `-final/` directories |
| Historical patient-use and published online results | `datasets/b2t25/supplementary/`; source-study evidence only |

Evaluation JSONL carries `trial_id`, session, reference, hypothesis and edit counts,
so Arda can join predictions to metadata. Checkpoint hashes, selection hashes and
test membership are frozen in each comparison ledger.

### Arda  Article and reporting

- Write the article using the team's methodology and verified experiment results.
- Implement a small module that reads evaluation outputs.
- Generate model comparison tables and charts for the article.
- Maintain the existing CI workflow and keep documented verification commands up to date.
- Write focused tests for the reporting module.

What you need from the dataset layer:

| Need | Where |
|---|---|
| Dataset description, citation, license, limitations | `datasets/b2t25/README.md` |
| Data section numbers (sessions, trials, hours, corpora, timeline) | `metadata/sessions.csv`, `metadata/trials.csv` |
| Electrode arrays and feature types (methods figure) | `metadata/feature_layout.csv` |
| Split sizes and leakage controls (methodology) | `datasets/b2t25/README.md` → *Splits* |
| Decoding performance versus post-implant day (published baseline, external reference with disclosed overlap) | `metadata/baseline_per_session.csv` joined with `metadata/sessions.csv` |
| Compaction effects and evaluation rules (methods, limitations) | dataset README, *Compaction effects* and *Evaluation contract* |
| Real-world patient benefit (daily use hours, words per minute, the participant's own ratings) | `supplementary/personal_use_days.csv`, `supplementary/personal_use_sentences.csv` |
| Real-time decoding accuracy over time (online WER/PER per day) | `supplementary/copy_task_online_days.csv`, `supplementary/copy_task_online.csv` |

### Shared agreements

- Each member writes tests for their own modules.
- Agree on module inputs and outputs before implementation.
- Use reproducible experiment settings and recorded random seeds.
- Keep test data separate from training and parameter tuning.
- Reporting uses the outputs produced by the evaluation module.
- Submit changes through pull requests; merge manually after CI passes.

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

After successful validation of a push to `main`, the same workflow automatically
publishes the exact validated wheel, source archive, and SHA-256 checksums as a
GitHub prerelease. Versions are generated from the stable project version and the
workflow run number, for example `0.1.0.dev12` / `v0.1.0.dev12`. Keep the version in
`pyproject.toml` a stable base version. Re-running a workflow reuses its release tag.
PRs and manual workflow runs never publish releases. No extra release secret is
needed; only the release job receives `contents: write`.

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
