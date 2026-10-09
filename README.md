# Paralysis machine learning pipeline

Python project foundation with automated tests, CI, package delivery, and a PR-only
development workflow. The dataset layer (loading, validation, splits and preprocessing)
is in place (Davut's part). Kıraç's model training, evaluation and pipeline integration
are implemented as **Tomris-Preview**; article writing and reporting remain Arda's part.

Kıraç and Davut's assigned tasks have been checked together against the code, real
data and completed experiment artifacts. See the [task verification record](docs/team-verification.md)
for the fixes, evidence and reproduction commands.

**Dataset recency:** use dataset releases from **2025 or later**, preferably **2026**.
This requirement concerns publication/release year. The pinned Brain-to-Text neural
data were added to Dryad on **2025-07-03**; all 45 sessions in that neural release
meet this requirement regardless of recording date. See the
[2026 dataset review](datasets/related-2026/README.md) for newer candidates.

**Completed pilot scope:** recordings acquired on or after **2025-01-01**. Six selected T15
sessions span 2025-01-10–2025-04-13. Original files stay unchanged; a separate split gives
407 train, 250 validation and 122 test trials. Models start from scratch. See the
[model guide](docs/model-method.md), [measured results](docs/tomris-2025-results.md), and
[related 2026 release](datasets/related-2026/README.md).
The six-session restriction is this pilot's frozen design, not the instructor's year rule.
No 2026 dataset is claimed as trained; existing results and artifacts are preserved.

```sh
uv run --frozen python -m paralysis_pipeline.scope --out artifacts/tomris-scope-2025
uv run --frozen python -m paralysis_pipeline.pipeline train --config experiments/tomris-preview-2025.json --out artifacts/tomris-preview-2025
```

**Research topic:** "paralysis-machine-learning-pipeline with neuralink benefits noval model and article".
The project asks what implanted, Neuralink-style brain–computer interfaces can do for
people with paralysis. We study this through speech decoding from intracortical motor
cortex recordings of a participant with paralysis.

## Dataset

[`datasets/b2t25/`](datasets/b2t25/README.md) is the team's entry point to the data. It
contains the Brain-to-Text '25 (BrainGate T15) metadata, train/val/test splits, a 3-session
development subset, and documentation of the source, the CC0 license and the
limitations. The full compact dataset (45 sessions, 9,498 labelled trials) and the
pretrained RNN baseline are published as release assets under the `data-v1` tag. Their
sizes and SHA-256 digests are pinned in `datasets/b2t25/manifest.json`.

One command downloads and verifies the full dataset into `datasets/b2t25/full/` (needs
`gh auth login` or `GH_TOKEN`; the same commands work in PowerShell):

```sh
uv run python -m paralysis_pipeline.download                                # full/
uv run python -m paralysis_pipeline.download --include native20ms baseline  # optional
```

Train with lazy, split-aware access, so memory follows the batch, not the dataset:

```python
import json
from pathlib import Path
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.pipeline import recording_sessions
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary

plan = json.loads(Path("experiments/tomris-preview-2025.json").read_text())
with CompactDataset(plan["data"], plan["splits"], sessions=recording_sessions(plan)) as ds:
    train_ids = ds.ids("train")
    vocab = SessionVocabulary.from_sessions(ds.sessions(train_ids))
    scaler = SessionStandardizer().fit(ds.iter_trials(train_ids))
    for batch in ds.iter_batches(train_ids, 32, vocab, scaler, shuffle=True, seed=0):
        ...
```

`uv run python -m paralysis_pipeline.dataset --batch-size 32` runs this workflow on the
downloaded data and prints whole-process peak RAM per stage. On macOS it peaked at
452 MiB for a full epoch, while all features as float32 would take 4.00 GiB. The dataset
README has the details: *Setting up the data* and *Training on the full dataset*.

## Team responsibilities

| Team Member | Main Responsibility | Suggested Modules | Status |
|---|---|---|---|
| **Kıraç** | Model development, evaluation, and pipeline integration | `model.py`, `train.py`, `evaluate.py`, `pipeline.py` | Implemented; [model and experiment guide](docs/model-method.md) |
| **Davut** | Dataset discovery, data preparation, data splitting, and validation strategy | `data.py`, `preprocessing.py`, `split.py`, `dataset.py`, `download.py` | Implemented ([#9](https://github.com/Gestusition/paralysis-machine-learning-pipeline/pull/9)); compaction experiment belongs to Kıraç |
| **Arda** | Article writing, a small results-reporting module, and existing CI maintenance | `reporting.py`, `.github/workflows/ci.yml` | Open |

### Kıraç: models and pipeline

- [x] Implement a fresh GRU baseline and Tomris-Preview using Davut's block/sentence
  leakage controls and a separate 2025+ recording scope.
- [x] Implement validation-only tuning and checkpoint selection, greedy CTC decoding and corpus PER.
- [x] Connect lazy data preparation, seeded training, frozen final comparisons and trial-level reporting outputs.
- [x] Write integration tests for leakage controls, checkpoint restore, exact interrupted-run resume,
  chronology, representation comparisons and known-signal learning.
- [x] Verify frozen validation selection and final comparisons against completed
  checkpoint state, including first-epoch and checkpoint-publication interruptions.

Tomris-Preview combines array/type group weighting, session adaptation and causal multiscale
temporal convolution at stride 1. It is a research candidate; scientific novelty and
superiority require evidence. See the [architecture and evaluation guide](docs/model-method.md)
for the prior-work comparison, reproducible commands, artifact schema and claim boundaries.
The existing compact installation and review-only mini GRU checkpoint are preserved.

What you need from the dataset layer:

| Need | Where |
|---|---|
| Download and verify the full dataset into the repo | `uv run python -m paralysis_pipeline.download` (pinned `manifest.json`) |
| Trials for full training (lazy, split-aware, bounded memory) | `dataset.CompactDataset`: `ids(split)`, `iter_trials`, `iter_batches` |
| Quick experiments on 3 sessions | `load_compact("datasets/b2t25/mini")` (eager, mini/debug only) |
| Train / val / test assignment | `datasets/b2t25/splits/splits.csv` (`split_standard`) |
| Long-term (months after implant) experiment | `split_chronological`: train before 2025; `calibration` and `test` from 2025 |
| Per-session normalisation fitted on train only | `preprocessing.SessionStandardizer` |
| Stable session → index mapping for day layers (save it with the model) | `preprocessing.SessionVocabulary` |
| CTC batches (padding, lengths, session index) | `preprocessing.make_batch(trials, vocabulary)` |
| CTC length headroom and maximum model time stride at 80 ms | `metadata/compaction_report.csv`; keep stride 1 or report dropped trials |
| Output classes | 41 CTC classes: `data.PHONEMES`, `metadata/phonemes.csv` |
| Pretrained GRU baseline (checkpoint, config, log), external reference only | release asset `t15-pretrained-rnn-baseline.zip`, `datasets/b2t25/baseline/args.yaml` |
| Test trials at the baseline's 20 ms input rate (int8-quantised, not the original floats) | release asset `b2t25-native-20ms-val.zip` |
| Published baseline PER per session (external reference) | `datasets/b2t25/metadata/baseline_per_session.csv` (best average 0.101) |
| Rules for final model comparisons | dataset README, *Evaluation contract* |

The pretrained checkpoint is **not an independent test** on our split. It was selected on
the official validation partition, which our test set comes from, and it was trained on
all sessions including 2025. A clean comparison means training and tuning a baseline on
our `train`/`val`, then evaluating every model once on the same `test` trial IDs. Kıraç's
completed experiments are:

- [x] Complete the three-seed GRU/Tomris comparison on the current 2025 scope.
- [x] Complete float20/int8_20/int8_80 comparison on the same scope.
  [Measured outcomes and limitations](docs/tomris-2025-results.md).
  [Earlier pilot results](docs/experiment-results.md) remain historical evidence from
  the same eligible 2025 neural release, under different experiment scopes.

Agreed interface: evaluation outputs should carry `trial_id` so they can be joined to
`metadata/trials.csv` (post-implant day, corpus) for reporting.

### Davut  Dataset and preprocessing

**Status:** every assigned task below is implemented in merged
[PR #9](https://github.com/Gestusition/paralysis-machine-learning-pipeline/pull/9).
The team's data is in
[`datasets/b2t25/`](datasets/b2t25/README.md), and the large files are in the
[`data-v1` release](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/data-v1).

The earlier [development-subset compaction pilot](docs/experiment-results.md) is retained
as historical evidence. The approved [2025-scope comparison](docs/tomris-2025-results.md)
also measures float20, int8_20 and int8_80 decoding on the same 122 test trials across five
test sessions. It uses one seed and a fixed epoch budget; accuracy preservation across all
45 sessions remains unestablished. The dataset README documents quantisation, clipping and
CTC-feasibility measurements.

- [x] Find a suitable dataset and document its source, license, and limitations.
  See [`datasets/b2t25/README.md`](datasets/b2t25/README.md) (Dryad, CC0, Card et al. 2024).
- [x] Implement data loading and schema/label validation: `data.py`
  (`read_raw_file`, `load_compact`, `DataValidationError`). The raw and compact loaders
  validate label dtype, shape, range, `seq_len` and padding, split names, file headers
  and group identities before converting anything.
- [x] Define and implement the training/test split and validation strategy: `split.py`.
  Splits are block-level with sentence-overlap exclusion; standard and chronological
  protocols are written to `splits/splits.csv` with a fixed seed. `check_no_leakage`
  validates table completeness and partition names, and checks every pair that must be
  independent, including val–test. It also confirms that chronological training uses no
  future session.
- [x] Implement preprocessing appropriate to the dataset: `preprocessing.py`, plus
  80 ms / int8 compaction in `data.py` and the dataset build in `build.py`.
- [x] Reproducible data acquisition and bounded-memory access:
  - `download.py` downloads the pinned `manifest.json` assets with streaming, resume
    and checksum verification before extraction.
  - `dataset.py` provides lazy, split-aware trial access with a bounded file cache.
  - Verified end to end on macOS 15.2 against the real release, including a killed
    and resumed download.
  - Measured whole-process peak RSS on the full dataset (4.00 GiB as float32): 58 MiB
    during download, and 452 MiB for an epoch at batch size 32 (command:
    `python -m paralysis_pipeline.dataset`).
- [x] Ensure preprocessing learns only from training data: `SessionStandardizer` fits on
  training trials only and is covered by tests. It accumulates statistics incrementally
  (measured: ≤ 5.1 MiB extra on the full train partition). `SessionVocabulary` keeps day
  indices stable across batches.
- [x] Write tests for data loading, preprocessing, and data splitting
  (`tests/test_data.py`, `test_split.py`, `test_preprocessing.py`, `test_build.py`,
  `test_supplementary.py`, `test_dataset.py`, `test_download.py`).
- [x] Independently verify all 9,498 compact trials against the original raw transform;
  reject malformed lazy input schemas, duplicate/invalid split rows and unexpected
  installed files before they can become experiment inputs.
- [x] Convert Dryad `t15_personalUse.pkl` and `t15_copyTask.pkl` for the article:
  `supplementary.py` (restricted unpickler, checksum-verified inputs). Output is in
  `datasets/b2t25/supplementary/`.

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
