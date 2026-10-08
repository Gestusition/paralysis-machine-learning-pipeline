# Paralysis machine learning pipeline

Python project foundation with automated tests, CI, package delivery, and a PR-only
development workflow. The dataset layer (loading, validation, splits and preprocessing)
is complete (Davut's part). Model training, evaluation and reporting are not implemented yet.

**Research topic:** "paralysis-machine-learning-pipeline with neuralink benefits noval model and article".
The project asks what implanted, Neuralink-style brain–computer interfaces can do for
people with paralysis. We study this through speech decoding from intracortical motor
cortex recordings of a participant with paralysis.

## Dataset

[`datasets/b2t25/`](datasets/b2t25/README.md) is the team's entry point to the data. It
contains the Brain-to-Text '25 (BrainGate T15) metadata, train/val/test splits, a 3-session
development subset, and documentation of the source, the CC0 license and the
limitations. The full compact dataset (45 sessions, 9,498 labelled trials) and the
pretrained RNN baseline are published as release assets under the `data-v1` tag:

```sh
gh release download data-v1 --dir datasets/b2t25
```

```python
from paralysis_pipeline.data import load_compact

trials = load_compact("datasets/b2t25/mini")  # or datasets/b2t25/full after download
```

## Team responsibilities

| Team Member | Main Responsibility | Suggested Modules | Status |
|---|---|---|---|
| **Kıraç** | Model development, evaluation, and pipeline integration | `train.py`, `evaluate.py`, `pipeline.py` | Open |
| **Davut** | Dataset discovery, data preparation, data splitting, and validation strategy | `data.py`, `preprocessing.py`, `split.py` | **Completed** ([#9](https://github.com/Gestusition/paralysis-machine-learning-pipeline/pull/9)) |
| **Arda** | Article writing, a small results-reporting module, and existing CI maintenance | `reporting.py`, `.github/workflows/ci.yml` | Open |

### Kıraç  Models and pipeline

- Implement baseline models and training workflows using Davut's data splits.
- Tune model parameters and evaluate performance.
- Connect data preparation, training, evaluation, and reporting.
- Write pipeline integration tests.

What you need from the dataset layer:

| Need | Where |
|---|---|
| Trials (features `(T, 512)` at 80 ms, phoneme ids, sentence, session) | `load_compact("datasets/b2t25/full")`, or `mini/` for quick runs |
| Train / val / test assignment | `datasets/b2t25/splits/splits.csv` (`split_standard`) |
| Long-term (months after implant) experiment | `split_chronological`: train before 2025; `calibration` and `test` from 2025 |
| Per-session normalisation fitted on train only | `preprocessing.SessionStandardizer` |
| CTC batches (padding, lengths, session index for day layers) | `preprocessing.make_batch` |
| Output classes | 41 CTC classes: `data.PHONEMES`, `metadata/phonemes.csv` |
| Pretrained GRU baseline (checkpoint, config, log) | release asset `t15-pretrained-rnn-baseline.zip`, `datasets/b2t25/baseline/args.yaml` |
| Baseline on our exact test trials | release asset `b2t25-native-20ms-val.zip` (20 ms, the baseline's input rate) |
| Baseline reference PER per session | `datasets/b2t25/metadata/baseline_per_session.csv` (best average 0.101) |

Agreed interface: evaluation outputs should carry `trial_id` so they can be joined to
`metadata/trials.csv` (post-implant day, corpus) for reporting.

### Davut  Dataset and preprocessing

**Status: completed.** Every Davut task below is done and delivered in
[PR #9](https://github.com/Gestusition/paralysis-machine-learning-pipeline/pull/9). The team's data is in
[`datasets/b2t25/`](datasets/b2t25/README.md), and the large files are in the
[`data-v1` release](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/data-v1).

- [x] Find a suitable dataset and document its source, license, and limitations.
  See [`datasets/b2t25/README.md`](datasets/b2t25/README.md) (Dryad, CC0, Card et al. 2024).
- [x] Implement data loading and schema/label validation: `data.py`
  (`read_raw_file`, `load_compact`, `DataValidationError`).
- [x] Define and implement the training/test split and validation strategy: `split.py`.
  Splits are block-level with sentence-overlap exclusion; standard and chronological
  protocols are written to `splits/splits.csv` with a fixed seed.
- [x] Implement preprocessing appropriate to the dataset: `preprocessing.py`, plus
  80 ms / int8 compaction in `data.py` and the dataset build in `build.py`.
- [x] Ensure preprocessing learns only from training data: `SessionStandardizer` fits on
  training trials only and is covered by tests.
- [x] Write tests for data loading, preprocessing, and data splitting
  (`tests/test_data.py`, `test_split.py`, `test_preprocessing.py`, `test_build.py`,
  `test_supplementary.py`).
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
| Decoding performance versus post-implant day (baseline) | `metadata/baseline_per_session.csv` joined with `metadata/sessions.csv` |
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
