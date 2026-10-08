# Brain-to-Text '25 (T15) team dataset

This folder is the team's single entry point to the data. It holds everything needed to
train, evaluate and report on speech decoding from intracortical neural signals, and it
is small enough to live in the repository. The full compact dataset and the pretrained
baseline are published as GitHub release assets (tag
[`data-v1`](https://github.com/Gestusition/paralysis-machine-learning-pipeline/releases/tag/data-v1)).

**Status:** complete. Built and documented by Davut as the dataset, preprocessing and
splitting owner. Every Davut task in the main [README](../../README.md) is done.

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
- **Compact format is lossy:** features are averaged to 80 ms bins and quantised to
  0.1 SD (max error 0.05 SD; correlation with the float data ≥ 0.998 on checked trials).
- **Uneven coverage:** early sessions use small vocabularies (`50-Word`, `Freq words`).
  Later sessions mostly use Switchboard sentences. There is a gap between July 2024 and
  January 2025.

## Contents

| Path | In git | What it is |
|---|---|---|
| `metadata/trials.csv` | yes | One row per labelled trial (9,498): ids, date, post-implant day, block, corpus, duration, sentence, phoneme sequence |
| `metadata/sessions.csv` | yes | One row per session: trial counts per source split, corpora, minutes of attempted speech |
| `metadata/blocks.csv` | yes | Official block description (date, block, corpus, split) |
| `metadata/feature_layout.csv` | yes | Meaning of each of the 512 feature columns |
| `metadata/phonemes.csv` | yes | CTC class id → ARPAbet phoneme (0 = blank, 40 = word boundary `\|`) |
| `metadata/baseline_per_session.csv` | yes | Per-session phoneme error rate (PER) of the pretrained RNN baseline at its best validation step |
| `splits/splits.csv` | yes | `trial_id`, `split_standard`, `split_chronological` |
| `supplementary/` | yes | Real-world use and online decoding results as CSV (see *Supplementary*) |
| `baseline/args.yaml` | yes | Training configuration of the pretrained baseline |
| `mini/` | yes | 3 compact sessions (day 27, 235, 606; 43 MB) for quick development |
| `full/` | release | All 45 sessions, compact 80 ms int8 (`b2t25-full-80ms.zip`, 686 MB) |
| `native_20ms/` | release | Official val trials at the original 20 ms resolution (`b2t25-native-20ms-val.zip`, 362 MB). Use these to run the pretrained baseline on our test set |
| — | release | `t15-pretrained-rnn-baseline.zip` (485 MB): baseline checkpoint, args and training log |

Summary: 45 sessions, 9,498 labelled trials, 46.5 hours of attempted speech, 8,573
distinct sentences, median 6 words (16.9 s) per trial.

### Getting the release assets

```sh
gh release download data-v1 --pattern 'b2t25-full-80ms.zip' --dir datasets/b2t25
cd datasets/b2t25 && unzip b2t25-full-80ms.zip && shasum -a 256 -c SHA256SUMS --ignore-missing
```

Download `b2t25-native-20ms-val.zip` and `t15-pretrained-rnn-baseline.zip` the same
way when you need them. Extracted folders are git-ignored.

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

Read the files with the loader instead of decoding them by hand:

```python
from paralysis_pipeline.data import load_compact

trials = load_compact("datasets/b2t25/mini")  # or datasets/b2t25/full
t = trials[0]
t.trial_id, t.features.shape, t.bin_ms, t.sentence, t.phonemes
```

## Splits

The official test files have no labels, so **official val becomes our test set**.
Validation is carved from the official training data as whole blocks, never as single
trials. Every session keeps at least one training block. Any held-out trial whose
sentence (normalised for case and punctuation) also appears in a set it is evaluated
against is marked `excluded`. `split.check_no_leakage` verifies that no block or
sentence is shared.

| `split_standard` | trials | use |
|---|---|---|
| `train` | 7,243 | fitting models and preprocessing |
| `val` | 703 | model selection and hyperparameter tuning |
| `test` | 1,264 | final numbers only, used once |
| `excluded` | 288 | repeated sentences (leakage guard) |

`split_chronological` (cutoff 2025-01-01) addresses the long-term question: train on
the first ~16 months, then test on sessions recorded 7–20 months later.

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
  training statistics.
- `gaussian_smooth`: stateless temporal smoothing. The baseline used σ = 2 bins at
  20 ms, which is about 0.5 bins at 80 ms.
- `make_batch`: zero-pads trials into CTC-ready arrays (features, lengths, labels,
  label lengths, session index for day-specific layers).

## Baseline reference

The pretrained baseline is a 5-layer GRU (768 units) with day-specific input layers,
trained on 20 ms features. Its best average validation PER is **0.101** (batch
96,000). Per-session PER ranges from 0.012 to 0.306; see
`metadata/baseline_per_session.csv`, which keeps the log's own `val`/`test` labels in
`log_split`. These numbers come from the original authors' log, not from our split. For a
fair comparison, run the checkpoint on our standard `test` trials from `native_20ms/`.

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
The pickles were checked against Dryad's SHA-256 digests. They were opened with
`supplementary.safe_load_pickle`, which refuses executable content. Regenerate them with:

```sh
uv run python -m paralysis_pipeline.supplementary --source brain-to-text-25 --out datasets/b2t25/supplementary
```

| File | Rows | Content |
|---|---|---|
| `personal_use_days.csv` | 81 | Daily hours of personal (conversation) use and number of sentences, post-implant days 25–251 |
| `personal_use_sentences.csv` | 24,158 | One row per sentence spoken through the BCI in daily life: day, duration, words, words per minute, the participant's own correctness rating. Decoded text is withheld by the authors for privacy |
| `copy_task_online.csv` | 1,718 | Real-time decoding during the copy task: cue vs decoded sentence, word and phoneme (pre-language-model) error counts. Logits were dropped |
| `copy_task_online_days.csv` | 16 | WER and PER per day and vocabulary size |

Key numbers (they reproduce the paper's figures):

- 250.7 hours of real-world use over 81 days. The paper reports more than 248 hours.
- Of 22,126 rated sentences, the participant rated 53.0% as correct, 32.3% as mostly
  correct and 14.7% as incorrect. Median speaking rate was 32.6 words per minute.
- Online WER was 0.44% with the 50-word vocabulary on day 25 (99.6% accuracy) and
  9.8% with the 125,000-word vocabulary on day 27 (90.2%). Over all 125k-vocabulary
  sentences WER was 4.5%.
