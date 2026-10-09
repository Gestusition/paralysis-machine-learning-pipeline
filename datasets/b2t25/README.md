# Brain-to-Text '25 (T15) team dataset

**The instructor's rule is dataset publication/release year: at least 2025, preferably 2026.**
The neural files used here were first added to the Dryad version dated **2025-07-03**.
The parent study and earlier supplementary files were published in 2024; their date is
distinct from the 2025 neural release. All 45 neural sessions are eligible under this rule.

**The completed pilot uses recording dates 2025-01-01 or later by experiment design.**
Storage retains the original 45-session dataset, while the model pipeline accesses
only six 2025 sessions. A separate block-stratified scope preserves these files and
the original splits. This subset is not required by the publication-year rule.
See [Tomris-Preview methodology](../../docs/model-method.md) and
[measured 2025-only results](../../docs/tomris-2025-results.md).

This folder is the team's single entry point to the data. It holds everything needed to
train, evaluate and report on speech decoding from intracortical neural signals, and it
is small enough to live in the repository. The full compact dataset and the pretrained
baseline are published as GitHub release assets (tag
[`data-v1`](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/data-v1)).

**Status:** Davut's dataset, preprocessing and splitting tasks are implemented in merged
PR #9 (see the main [README](../../README.md)). Kıraç's model and experiment work is
documented in the [model guide](../../docs/model-method.md) and
[verified 2025-only results](../../docs/tomris-2025-results.md):

1. The three-seed, scratch-trained GRU/Tomris-Preview comparison is complete.
2. The fixed-budget float20/int8_20/int8_80 comparison is complete on the same 2025-only
   scope. It is a single-seed result on five test sessions, not evidence of accuracy
   preservation across all 45 sessions.
3. The earlier three-session development-subset compaction pilot remains available as
   historical evidence in [the experiment archive](../../docs/experiment-results.md).

## Why this dataset fits the project

The project asks what an implanted, Neuralink-style brain–computer interface (BCI) can
do for people with paralysis. This dataset records a person with paralysis attempting to
speak, using implanted microelectrodes, and pairs each recording with the sentence they
were trying to say. That makes it a direct testbed for decoding intended speech from the
motor cortex:

- **Participant:** T15, a 45-year-old man with ALS who has tetraparesis (weakness of all
  four limbs) and severe dysarthria (paralysis of the speech muscles). He is enrolled in
  the BrainGate2 clinical trial (NCT00912041).
- **Implant:** four 64-electrode Utah arrays (256 electrodes) in the left ventral
  precentral gyrus. Like Neuralink's N1, this is an intracortical device that records
  spiking activity. It is **not** Neuralink data, and the article should describe it as
  "an intracortical BCI comparable to Neuralink-type implants".
- **Time span:** 45 sessions from post-implant day 25 to day 636 (about 20 months). This
  supports long-term questions such as how decoding holds up over months and how much
  recalibration a patient would need.

### Published clinical results (Card et al., 2024)

These are useful context for the article's discussion of patient benefit:

- On day 25 after implantation, the first day of use, accuracy was 99.6% with a
  50-word vocabulary after 30 minutes of calibration.
- On the second day, after 1.4 more hours of training, accuracy was 90.2% with a
  125,000-word vocabulary.
- Over 8.4 months, accuracy stayed at 97.5%. He used the system in self-paced
  conversation at about 32 words per minute for more than 248 cumulative hours.

## Source, license, citation

| | |
|---|---|
| Source | Dryad, <https://doi.org/10.5061/dryad.dncjsxm85> (version updated 2025-07-03) |
| License | **CC0 1.0** (public domain dedication, as reported by the Dryad API) |
| Dataset citation | Card N., Wairagkar M., Iacobacci C. et al. (2025). *Data for: An accurate and rapidly calibrating speech neuroprosthesis.* Dryad. |
| Paper | Card N. S. et al. (2024). An accurate and rapidly calibrating speech neuroprosthesis. *NEJM* 391:609–618. <https://doi.org/10.1056/NEJMoa2314132> |
| Reference code | <https://github.com/Neuroprosthetics-Lab/nejm-brain-to-text> (source of `metadata/blocks.csv` and the phoneme table) |

## Limitations (state these in the article)

- **One participant with ALS.** Results may not carry over to other people or to other
  causes of paralysis (spinal cord injury, stroke). Speech-motor-cortex decoding also
  assumes the cortex is intact.
- **Attempted speech in a copy task:** sentences were cued on a screen. Free
  conversation is not part of the labelled neural data.
- **The official test split is unlabelled** (Kaggle Brain-to-Text '25 challenge), so it
  is not used. Our test set is built from the official validation files (see *Splits*).
- **Already normalised:** each feature is z-scored online against the preceding 20
  trials. Raw firing rates are not available.
- **Compact format is lossy** in two separate ways: lower time resolution (80 ms) and
  int8 quantisation. See *Compaction effects* for the measured 2025-scope comparison and
  its limits; accuracy preservation across all 45 sessions remains unverified.
- **Uneven coverage:** early sessions use small vocabularies (`50-Word`, `Freq words`).
  Later sessions mostly use Switchboard sentences. There is a gap between July 2024 and
  January 2025.

## Contents

| Path | In git | What it is |
|---|---|---|
| `manifest.json` | yes | Pinned dataset version, release tag, asset names, sizes, SHA-256 digests and target folders, used by the downloader |
| `metadata/trials.csv` | yes | One row per labelled trial (9,498): ids, date, post-implant day, block, corpus, duration, sentence, phoneme sequence, compact bin count, minimum CTC frames, clipped values, maximum quantisation error |
| `metadata/compaction_report.csv` | yes | Per session: clipped values, maximum quantisation error, CTC length headroom and the largest feasible model time stride at 80 ms |
| `metadata/sessions.csv` | yes | One row per session: trial counts per source split, corpora, minutes of attempted speech |
| `metadata/blocks.csv` | yes | Official block description (date, block, corpus, split) |
| `metadata/feature_layout.csv` | yes | Meaning of each of the 512 feature columns |
| `metadata/phonemes.csv` | yes | CTC class id → ARPAbet phoneme (0 = blank, 40 = word boundary `\|`) |
| `metadata/baseline_per_session.csv` | yes | Per-session phoneme error rate (PER) of the pretrained RNN baseline at its best validation step. This is an external reference, not an independent test (see *Baseline reference*) |
| `splits/splits.csv` | yes | `trial_id`, `split_standard`, `split_chronological` |
| `supplementary/` | yes | Real-world use and online decoding results as CSV (see *Supplementary*) |
| `baseline/args.yaml` | yes | Training configuration of the pretrained baseline |
| `mini/` | yes | 3 compact sessions (day 27, 235, 606; 43 MB) for quick development |
| `full/` | release | All 45 sessions, compact 80 ms int8 (`b2t25-full-80ms.zip`, 686 MB) |
| `native_20ms/` | release | Official val trials at the original 20 ms **time resolution**, still **int8-quantised** (0.1 SD steps). They are not the original float features (`b2t25-native-20ms-val.zip`, 362 MB). Use them to run the pretrained baseline at its native input rate |
| — | release | `t15-pretrained-rnn-baseline.zip` (485 MB): baseline checkpoint, args and training log |

Summary: 45 sessions, 9,498 labelled trials, 46.5 hours of attempted speech, 8,573
distinct sentences, median 6 words (16.9 s) per trial.

### Setting up the data (one command)

`manifest.json` in this folder pins the dataset version, the release tag, every asset's
size and SHA-256, and the folder each asset unpacks to. The downloader trusts only these
pinned values:

- Each download streams to `<name>.part` and is accepted only after size and digest
  match the manifest.
- An interrupted download keeps its `.part` file; a rerun resumes it (HTTP range) or
  restarts.
- A corrupt file is deleted and never used.
- Each archive is verified again before extraction, unpacked with path-traversal and
  file-count checks, then moved into place.
- The `.complete` marker records every extracted file's path, size and SHA-256.
- **Every run re-verifies the installed files** against that record. If a file is
  missing, truncated or modified, the folder is rebuilt from the verified archive (the
  archive is downloaded again if it is gone). If the result still fails verification,
  the command exits with an error. A broken install is never reported as ready.

The repository is private, so the downloader needs GitHub credentials: it reads
`GH_TOKEN`, `GITHUB_TOKEN` or `gh auth token`.

macOS / Linux, from a clean checkout:

```sh
git clone https://github.com/Gestusition/paralysis-machine-learning-pipeline.git
cd paralysis-machine-learning-pipeline
uv sync --locked
gh auth login          # once; or export GH_TOKEN=<token>
uv run python -m paralysis_pipeline.download                                # full/ (654 MiB)
uv run python -m paralysis_pipeline.download --include native20ms baseline  # optional extras
```

Windows PowerShell: the same commands with PowerShell syntax. These have **not yet been
run on Windows**; the downloader itself is plain Python and was run on macOS.

```powershell
git clone https://github.com/Gestusition/paralysis-machine-learning-pipeline.git
Set-Location paralysis-machine-learning-pipeline
uv sync --locked
gh auth login          # once; or $env:GH_TOKEN = "<token>"
uv run python -m paralysis_pipeline.download
uv run python -m paralysis_pipeline.download --include native20ms baseline
```

Options:

- `--remove-archives` deletes each zip after a verified extraction.
- `--root` and `--manifest` change the locations.

The data lands in `datasets/b2t25/full/` (plus `native_20ms/` and
`t15_pretrained_rnn_baseline/` when included). All of these are git-ignored.

Verified end to end on **macOS 15.2 (arm64), Python 3.14.6**, from a fresh clone at
commit `cb4cd8d`, against the real private `data-v1` release:

- **Download:** 654 MiB downloaded and verified in 134 s, with a peak process RSS of
  58 MiB.
- **Rerun:** printed "already set up" and downloaded nothing.
- **Interruption:** killed with SIGKILL at 50 MB, leaving only the `.part` file and no
  `full/`. The rerun resumed at byte 50,331,648 with an HTTP range request, then
  verified and extracted.
- **Corruption:** after both `full/.complete` and the archive were corrupted, the rerun
  downloaded again and repaired the setup.
- **Integrity of the extracted files** (commit `8eb8543`):
  - Rerunning an intact install re-hashed all 45 files in 1.0 s, with 49 MiB peak RSS.
  - After one file was deleted and one byte of another changed (same size), the run
    reported `installation damaged (content changed: t15.2023.10.13.h5); repairing` and
    rebuilt the folder from the local archive in 3.7 s, with 54 MiB peak RSS.
  - With the archive also deleted, the run downloaded it again and repaired.
  - The final rerun reported `45 files verified`.

`B2T25_LIVE=1 uv run pytest -m network` checks the manifest against the live release:
names, sizes and GitHub's SHA-256 digests.

Manual alternative with the GitHub CLI: download `SHA256SUMS` together with the
archive, and verify **before** extracting:

```sh
gh release download data-v1 --dir datasets/b2t25 --pattern SHA256SUMS --pattern b2t25-full-80ms.zip
cd datasets/b2t25 && shasum -a 256 -c SHA256SUMS --ignore-missing && unzip -q b2t25-full-80ms.zip
```

## Features

Each trial is a `(time bins, 512)` matrix:

- columns 0–255: **threshold crossings** (spike counts at −4.5 RMS)
- columns 256–511: **spike band power**
- inside each half there are 64 electrodes per array, in this order: ventral 6v,
  area 4, 55b, dorsal 6v

## Compact file format (`t15.<YYYY>.<MM>.<DD>.h5`)

File attributes: `format_version=1`, `session`, `bin_ms` (80, or 20 for `native_20ms`),
and `scale=10`. Each trial is a group named `<session>_b<block>_t<trial>` containing:

- `features`: int8 `(T, 512)`; float value = `features / scale`
- `phonemes`: uint8 class ids 1–40, unpadded
- attributes `block`, `trial`, `source_split` (`train`/`val`), `sentence`, `n_raw_steps`

`read_compact_session` and `load_compact` validate every file before returning it:

- the header: version, session name, `bin_ms` as a multiple of 20, and a positive finite
  `scale`
- every group name against its block and trial attributes
- `source_split`, the bin count implied by `n_raw_steps`, and int8 features
- labels: 1-D integer arrays with ids 1–40 and a non-empty sentence

Any violation raises `DataValidationError`. The raw loader applies the same label rules
to the original arrays before narrowing their dtype. It also requires `seq_len` to be an
integer within the stored length, with zero padding after it.

### Training on the full dataset: lazy access

Use `paralysis_pipeline.dataset.CompactDataset` for full-data work:

- It builds an index of all 9,498 trials from HDF5 attributes and shapes only. No
  feature arrays are read at this point.
- You select split IDs first.
- It reads and validates a trial's arrays only when that trial or its batch is
  requested.
- Open files are capped by an LRU cache (`max_open_files`).
- Pickling drops open handles, so each loader worker opens its own files.

```python
from paralysis_pipeline.dataset import CompactDataset
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary

with CompactDataset(
    "datasets/b2t25/full", "datasets/b2t25/splits/splits.csv", max_open_files=4
) as ds:
    train_ids = ds.ids("train")  # val/test: ds.ids("val"), ds.ids("test")
    vocab = SessionVocabulary.from_sessions(ds.sessions(train_ids))
    vocab.save("artifacts/sessions.json")  # keep with the model
    scaler = SessionStandardizer().fit(ds.iter_trials(train_ids))  # streams train only
    for epoch in range(n_epochs):
        for batch in ds.iter_batches(train_ids, 32, vocab, scaler, shuffle=True, seed=epoch):
            ...  # batch.features (B, T, 512), batch.labels, lengths, session_index
```

Tests check that:

- building the index reads no arrays;
- loading one trial reads only that trial;
- fitting on train IDs never reads a validation or test trial;
- the file-handle cache stays within its bound.

One command runs this whole workflow on the downloaded data and reports the
**total peak resident memory of the process** after each stage: index → split selection
→ streaming train-only fit → shuffled, normalised, padded batches.

```sh
uv run python -m paralysis_pipeline.dataset --batch-size 32 --max-open-files 4
```

Measured on macOS 15.2 (arm64), Python 3.14.6, commit `cb4cd8d`, standard split
(train 7,243 / val 703 / test 1,264), one epoch, workers = 0. Index of 9,498 trials;
all features as float32 would take 4.00 GiB:

| batch size | `max_open_files` | largest batch | baseline (imports) | after index | after train-only fit | after one epoch |
|---|---|---|---|---|---|---|
| 8 | 1 | 9.6 MiB | 54 MiB | 68 MiB | 130 MiB | 243 MiB |
| 32 | 4 | 38.3 MiB | 62 MiB | 76 MiB | 175 MiB | 452 MiB |
| 128 | 4 | 153.2 MiB | 55 MiB | 70 MiB | 167 MiB | 976 MiB |

All values are whole-process peak RSS, measured with `getrusage` on macOS and Linux and
the peak working set on Windows. Index metadata adds about 14 MiB. Feature memory
follows the batch size: each batch exists as loaded, normalised and padded copies. It
does not follow the dataset size. A test checks that no more than one batch of
loaded feature arrays is alive at any time while iterating.

For the 3-session `mini/` folder or for debugging, the eager helpers
`load_compact` and `read_compact_session` are still available:

```python
from paralysis_pipeline.data import load_compact

trials = load_compact("datasets/b2t25/mini")  # loads everything: mini/debug only
t = trials[0]
t.trial_id, t.features.shape, t.bin_ms, t.sentence, t.phonemes
```

## Splits

The official test files have no labels, so **official val becomes our test set**.
Validation is carved from the official training data as whole blocks, never as single
trials. Every session keeps at least one training block. Any held-out trial whose
sentence (normalised for case and punctuation) also appears in a set it is evaluated
against is marked `excluded`.

`split.check_no_leakage(refs, assignment, protocol)` guards every split table:

- The table must cover exactly the known trials and use only the protocol's partition
  names.
- These pairs must share no block and no sentence: train–val, train–test and val–test.
  The chronological protocol also checks calibration–val and calibration–test.
- In the chronological protocol, every train/val session must precede every
  calibration/test session.

Both committed tables pass this guard.

| `split_standard` | trials | use |
|---|---|---|
| `train` | 7,243 | fitting models and preprocessing |
| `val` | 703 | model selection and hyperparameter tuning |
| `test` | 1,264 | final numbers only, used once |
| `excluded` | 288 | repeated sentences (leakage guard) |

`split_chronological` (cutoff 2025-01-01) addresses the long-term question: train on
the first ~16 months, then test on sessions recorded 7–20 months later. A result counts
as evidence of generalisation to future sessions only if the model saw **no 2025
session** during training or tuning. Report zero-shot results (no 2025 data at all)
separately from results that use the `calibration` pool.

| `split_chronological` | trials | use |
|---|---|---|
| `train` / `val` | 6,637 / 657 | sessions before 2025 |
| `calibration` | 612 | 2025 official-train blocks, for few-shot recalibration experiments |
| `test` | 149 | 2025 official-val blocks |
| `unused` / `excluded` | 1,253 / 190 | pre-2025 official val; repeated sentences |

The split seed is `split.SPLIT_SEED = 20261008`.

```python
import csv

splits = {
    r["trial_id"]: r["split_standard"]
    for r in csv.DictReader(open("datasets/b2t25/splits/splits.csv"))
}
train = [t for t in trials if splits[t.trial_id] == "train"]
```

## Preprocessing

`paralysis_pipeline.preprocessing` provides:

- `SessionStandardizer`: per-session z-scoring **fitted on training trials only**.
  Sessions not seen during fitting (for example chronological test days) use the pooled
  training statistics. Statistics are accumulated one trial at a time with a numerically
  stable parallel update. The population standard deviation and the `min_std` floor are
  unchanged, and tests check equivalence with the whole-array calculation. Measured on
  the full standard train partition (7,243 trials, 2.98 GiB of float32 features in
  memory): fitting allocated at most 5.1 MiB beyond the loaded trials and took 6.6 s.
  The previous version's float64 copy would have needed about 6.0 GiB (estimate, not
  measured).
- `gaussian_smooth`: stateless temporal smoothing. The baseline used σ = 2 bins at
  20 ms, which is about 0.5 bins at 80 ms.
- `SessionVocabulary`: a fixed session → index mapping for day-specific layers. Create
  it once per experiment from the training trials and save it with the model
  (`vocab.save("sessions.json")`). With `unseen="error"` (default), an unknown session
  raises an error. With `unseen="dedicated"`, all unseen sessions share one reserved
  extra index (`vocab.size` counts it). Another day's index is never reused.
- `make_batch(trials, vocabulary)`: zero-pads trials into CTC-ready arrays (features,
  lengths, labels, label lengths, session index). The vocabulary is required, so session
  indices are stable across batches.

```python
from paralysis_pipeline.preprocessing import SessionStandardizer, SessionVocabulary, make_batch

vocab = SessionVocabulary.from_trials(train)  # once per experiment
vocab.save("artifacts/sessions.json")
scaler = SessionStandardizer().fit(train)
batch = make_batch(scaler.transform(train[:16]), vocab)
```

## Compaction effects

The compact format applies two separate transformations. Each was measured on all
9,498 labelled trials (`metadata/compaction_report.csv`, per-trial columns in
`trials.csv`):

| Effect | What it changes | Measured |
|---|---|---|
| Temporal averaging (20 ms → 80 ms) | Time resolution. Within-80 ms dynamics are lost by design; this is not an approximation error | Compared in the fixed-budget 2025-scope experiment; see the results below. This does not establish accuracy preservation across all 45 sessions. |
| int8 quantisation (0.1 SD steps) | Value precision, measured against the time-averaged float values | Max absolute error 0.050 SD on every trial |
| Clipping (outside ±12.7 SD) | Values that do not fit int8 | 0 clipped values. The source features never exceed ±10 |

The 0.05 SD bound holds only for unclipped values; clipped values could have larger
errors. The build therefore counts clipped values per trial. The earlier correlation
check (≥ 0.998 on 24 trials of one session) compared compact values with time-averaged
floats. It measures quantisation only, not the effect of averaging.

`native_20ms/` keeps the 20 ms time resolution but uses the same int8 quantisation
(max error 0.050 SD, 0 clipped values over its 1,426 trials). Running the pretrained
baseline on it is therefore an input change from the original float features, and
results must disclose this.

**CTC feasibility and model stride.** CTC needs at least one output frame per phoneme,
plus one extra frame for every repeated adjacent phoneme (`ctc_min_bins`). At 80 ms,
every trial is feasible. The tightest trial has 1.22 bins per required frame. If a
model further reduces time resolution:

- with stride 2, 1 trial becomes infeasible
- with stride 3, 5 trials
- with stride 4, 11 trials

(exact criterion: `ceil(n_bins / stride) >= ctc_min_bins`)

The baseline's stride of 4 at 20 ms gives the same 80 ms output rate as a stride-1
model on compact inputs. Models on 80 ms inputs should therefore keep stride 1, or
report how many trials they drop.

An earlier [controlled pilot](../../docs/experiment-results.md) compared original float
20 ms, int8 20 ms and int8 80 ms inputs on development-subset trials. Only 59 test trials
from two sessions were eligible, and the 20 ms models were still learning at the fixed
epoch limit.

The approved [2025-scope comparison](../../docs/tomris-2025-results.md#compaction-approved-2025-only-scope)
uses 122 shared test trials from five sessions. It measured test PERs of 75.2914% (float20),
75.2630% (int8_20) and 64.2024% (int8_80), with one seed and a 30-epoch budget; the int8_80
run selected its final allowed epoch. These results do not establish equivalence, lossless
compaction or accuracy preservation across all 45 sessions. The original cleaned compact
data and splits are unchanged.

## Baseline reference (external, not an independent test)

The pretrained baseline is a 5-layer GRU (768 units) with day-specific input layers,
trained on 20 ms features by the dataset authors. Its best average validation PER is
**0.101** (batch 96,000). Per-session PER ranges from 0.012 to 0.306; see
`metadata/baseline_per_session.csv`, which keeps the log's own `val`/`test` labels in
`log_split`.

Treat these numbers, and any result of running this checkpoint, as an **external
reference only**:

- **Checkpoint-selection overlap.** The checkpoint was selected on the official
  validation partition. Our standard `test` set is a subset of that same partition, so
  evaluating the checkpoint on our test set is not an independent final test.
- **Future sessions seen.** The checkpoint was trained on all 45 sessions, including
  2025 (`baseline/args.yaml`). It cannot be evidence for chronological generalisation.
- **Input change.** `native_20ms/` is int8-quantised, not the original float input.

## Evaluation contract

Final model comparisons in the article must follow this protocol:

1. **Train** every compared model, including a baseline reimplementation, on `train` of
   the chosen protocol only.
2. **Select and tune** checkpoints, hyperparameters and preprocessing on `val` only.
   Fit `SessionStandardizer` on `train` only.
3. **Evaluate once** on `test`, with the same `trial_id` set and the same metrics (PER;
   WER if a language model is added) for every model. Disclose input resolution (20 or
   80 ms), quantisation and any dropped trials.
4. **Chronological protocol:** models must not see any 2025 session in steps 1–2. Use
   `calibration` trials only in explicitly labelled recalibration experiments, and
   report zero-shot results separately.
5. **Outputs** carry `trial_id`, so results join to `metadata/trials.csv`.

Training the baseline and running these experiments is model development (owner:
Kıraç). This dataset layer provides the splits, guards and documentation for them.

## Rebuilding

```sh
uv run python -m paralysis_pipeline.build \
  --raw-root brain-to-text-25/t15_copyTask_neuralData/hdf5_data_final \
  --out datasets/b2t25 --blocks-csv datasets/b2t25/metadata/blocks.csv \
  --baseline-dir brain-to-text-25/t15_pretrained_rnn_baseline/t15_pretrained_rnn_baseline
```

The raw Dryad download goes in `brain-to-text-25/`, which is git-ignored.

## Supplementary: real-world use and online decoding

`supplementary/` holds CSV conversions of two more files from the same Dryad record.
The pickles were checked against Dryad's SHA-256 digests, now pinned in
[`supplementary-source.json`](supplementary-source.json). Download the two `.pkl`
files from the [publisher page](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85)
into `brain-to-text-25/`. The command below checks both sizes and SHA-256 values
before loading or writing any output. `supplementary.safe_load_pickle` restricts
reconstruction to its builtin/NumPy allowlist. Regenerate the tables with:

```sh
uv run python -m paralysis_pipeline.supplementary --source brain-to-text-25 --out artifacts/supplementary-verified --manifest datasets/b2t25/supplementary-source.json
```

| File | Rows | Content |
|---|---|---|
| `personal_use_days.csv` | 81 | Daily hours of personal (conversation) use and number of sentences, post-implant days 25–251 |
| `personal_use_sentences.csv` | 24,158 | One row per detailed trial record: day, duration, words, words per minute and rating. 22,126 rows have a user rating; the rest are no-rating, timeout or blank-trial records. Decoded text is withheld by the authors for privacy |
| `copy_task_online.csv` | 1,718 | Real-time decoding during the copy task: cue vs decoded sentence, word and phoneme (pre-language-model) error counts. Logits were dropped |
| `copy_task_online_days.csv` | 16 | WER and PER per day and vocabulary size |

The daily aggregate reports 24,159 trials, while the detailed table has 24,158 rows.
The aggregate count for post-implant day 76 is 85; 84 detailed rows are present for that
day. Both source values are preserved, and no missing detail row is fabricated.

Key numbers (they reproduce the paper's figures):

- 250.7 hours of real-world use over 81 days. The paper reports more than 248 hours.
- Of 22,126 rated sentences, the participant rated 53.0% as correct, 32.3% as mostly
  correct and 14.7% as incorrect. Median speaking rate was 32.6 words per minute.
- Online WER was 0.44% with the 50-word vocabulary on day 25 (99.6% accuracy) and
  9.8% with the 125,000-word vocabulary on day 27 (90.2%). Over all 125k-vocabulary
  sentences WER was 4.5%.
