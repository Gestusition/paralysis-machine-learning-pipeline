# T15 neural release, May 2026

This is the project's current training dataset. The full neural archive was first
added to the [Dryad release](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f)
on **2026-05-08**. The preceding 2025 control-experiment release and the 2025 paper
are distinct from this 2026 neural-data release. The source recordings themselves
span post-implant days 25–195 (2023-08-11 through 2024-01-28). Eligibility follows
the instructor's **publication/release-year** requirement.

`manifest.json` pins publisher version 441124, neural file 4750565, CC0-1.0,
26,158,469,306 bytes and SHA-256
`26e40f7aa693345a181ad175d9f0b3dbadadc45a82a9461711da2fdc0e1292dc`.
The downloaded archive matched both size and SHA-256 before preparation.

## Prepared data

There are **37 sessions and 8,489 trials**. `voice.py` imports the original neural
MATLAB arrays and sentence cues. The published voice-model weights, synthesized
audio and LPCNet targets are outside this phoneme-CTC experiment.

The released features are threshold crossings and spike-band power for 256
electrodes in four arrays, ordered v6v / M1 / 55b / d6v. They have already undergone
the publisher's causal log transform, rolling normalization over the past 10 seconds
and 1.5-second sigmoid smoothing. Our column order is threshold crossings first,
then spike power: eight 64-channel array/type groups.

Each prepared session file stores four deterministic views of the same 10 ms inputs:

| View | Transform |
|---|---|
| `voice2026-float20` | Average two original bins; float32 |
| `voice2026-float80` | Average eight original bins; float32 |
| `voice2026-int8_20` | Same 20 ms average, scale-10 rounding/clipping, int8 |
| `voice2026-int8_80` | Same 80 ms average, scale-10 rounding/clipping, int8 |

Short final groups are averaged using their actual count. All views share trial IDs
and targets. Five values clip at 80 ms; 39 values clip at 20 ms across the full set.
All 8,489 trials have sufficient 80 ms frames for the CTC targets and adjacent repeats.
No CTC-infeasible trial is dropped. Precomputed views keep repeated training access
bounded by the batch and file cache; source arrays remain in the original archive.

## Targets and split

Phoneme references are **cue-derived canonical pronunciations**, using CMUdict's
first pronunciation, without stress and with word boundaries. They are not acoustic
phoneme annotations of the participant's realizations. Lexicon version/hash and the
frozen correction rules are recorded in `source.json`. `cue-corrections.json` makes
the few source spelling/encoding repairs explicit. `source_sentence` preserves the
original meaningful cue text, alongside the canonical label text.
The `aking` → `making` repair is inferred for one training cue
(`t15.2023.08.18_b00_t160`); its intended spelling is uncertain. It does not modify
a test reference, and the original cue remains available for inspection.
CMUdict data carry a separate Carnegie Mellon license; the Python wrapper is a
GPL-3.0-or-later dependency. See [third-party notices](../../THIRD_PARTY_NOTICES.md)
for attribution and the dictionary notice retained with the derived labels.

The fixed chronological whole-session split is:

| Partition | Sessions | Trials |
|---|---:|---:|
| Train | 25 | 5,118 |
| Validation | 6 | 1,496 |
| Test | 6 | 1,750 |
| Excluded sentence/pronunciation overlaps | — | 125 |

Training precedes validation, which precedes test. Both normalized sentence and
canonical phoneme-sequence overlaps are removed from held-out partitions. Every
source trial remains accounted for in metadata and assignments. `block=0` denotes
the whole-session grouping; it is not a claim about original acquisition block IDs.
The source supplies no official train/val split, hence `source_split=unassigned`.

Our additional per-session/pooled normalization and session vocabulary fit only
training trials. New validation/test sessions use pooled training statistics and a
fixed identity session adapter. The publisher's preceding causal preprocessing is
part of the released inputs and is disclosed separately above.

## Reproduce

Download, verify and prepare in one step. The public checkout includes frozen tables,
so preparation goes into a fresh directory:

```powershell
uv sync --locked
uv run --frozen python -m paralysis_pipeline.download --dir artifacts --prepare artifacts/voice-source-new
```

The downloader takes the Dryad file id, size and SHA-256 from `source.json`, resumes an
interrupted `.part` download (Dryad requires an API token in `DRYAD_TOKEN`, or place a
browser-downloaded archive in `--dir`), and refuses a prepared directory whose session files,
metadata or split table differ from the frozen digests. If the archive is already on
disk, run `python -m paralysis_pipeline.voice --archive <zip> --out <fresh dir>
--overrides datasets/voice2026/cue-corrections.json` directly.

Preparation verifies the archive, checks participant/session/bin metadata and array
shapes, builds all views, and records source-file, metadata and split hashes. Existing
prepared outputs are protected; choose a fresh output location to rebuild them.
The [experiment guide](../../docs/model-2026-method.md#reproduce-and-hand-off)
shows how to point a copy of each plan at this directory and train/evaluate it.
GPU runs use the separate official CUDA environment and `--device cuda`.

`metadata/trials.csv`, `splits/splits.csv` and `source.json` form the reporting handoff.
Large neural arrays and model/prediction artifacts remain ignored by Git. Evaluation
outputs carry `trial_id` for joining to these tables.

Dataset/data-format attribution: Wairagkar et al.,
[An instantaneous voice synthesis neuroprosthesis](https://doi.org/10.1038/s41586-025-09127-3),
Nature (2025); [neural dataset release](https://doi.org/10.5061/dryad.2280gb64f) (2026).
The publisher's [reference software](https://github.com/Neuroprosthetics-Lab/brain-to-voice-2025)
documents the MATLAB format and has an academic software license. This pipeline's
adapter and PyTorch decoders are maintained in this repository.
