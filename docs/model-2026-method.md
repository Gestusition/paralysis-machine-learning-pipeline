# Tomris on the 2026 T15 neural release

The main study uses the [T15 neural archive first released on 2026-05-08](../datasets/voice2026/README.md).
It contains 8,489 trials across 37 sessions. The archive was downloaded and verified
against its pinned publisher size and SHA-256, then converted by `voice.py`.
No published voice-model weights initialize these decoders.
All 31 registered runs are complete. See the [measured results](tomris-2026-results.md)
for every seed, representation, component control and uncertainty interval.

## Task and prospective protocol

The task is offline attempted-speech phoneme decoding. References come from sentence
cues through a frozen CMUdict pronunciation rule, with explicit source spelling/encoding
repairs. They describe intended canonical phonemes rather than acoustic annotations.
There are 41 CTC classes, including blank and word boundaries.

Chronological whole sessions are held out: 25 training sessions (5,118 trials), six
validation sessions (1,496 trials), and six test sessions (1,750 trials). Another
125 trials are excluded for sentence/pronunciation overlap. Preprocessing and
session vocabulary fit only train. Unknown days use pooled training normalization
and an identity feature adapter. All representations retain identical trial assignments.
The publisher's earlier causal normalization/smoothing is part of the released input.

Only training/validation are used during architecture and learning-rate exploration.
The registered plans, worker locks, histories, stopping state and checkpoint hashes
freeze selection before final test decoding. Test directories are immutable ledgers.
All three training seeds are reported; no best-seed selection is used.

This is the same participant as the earlier Brain-to-Text work. The sources share
25 recording dates, and 4,855 new trial rows match an earlier session/cue pair.
None of this experiment's 1,750 test rows matches such a pair in that older metadata.
Metadata matches do not prove identical neural trials. These new models start from
scratch; the study is not an independent participant replication.

## Architectures

Every decoder operates at stride one and uses the same train-only preprocessing,
session gain/bias, unseen-day fallback, session dropout and CTC head.

The first [registered comparison](../experiments/tomris-2026.json) uses a width-96,
two-layer GRU and width-96, five-block Tomris-Preview. Tomris weights eight physical
array/type projections with framewise gates and applies residual causal depthwise
convolutions with dilations 1/2/4/8/16. Its receptive field is 125 frames (10 seconds
on the primary 80 ms view). This evaluates the original TCN hypothesis on the new data.

Validation motivated a second [registered comparison](../experiments/tomris-fusion-2026.json):
**Tomris-Fusion** retains that physical-group/multiscale encoder and adds a single
unidirectional GRU memory layer with a residual connection. This lets the encoder's
local features feed a full-prefix memory before the CTC head. The controlled GRU uses
width 112 and two layers, matching parameter count closely: **240,809 GRU parameters
versus 237,201 Tomris-Fusion parameters**, including session adapters (1.50% fewer).
Both encoders are causal. Known components and these combinations do not establish
scientific priority; claimed benefit must come from controlled measurements.
The [prior-work comparison](legacy-model-method.md#relation-to-prior-work)
attributes established speech decoding, TCN and session adaptation ingredients.

All plans tune lr=0.001/0.003 within seeds 0/1/2 using validation corpus PER only.
Settings: AdamW, weight decay 0.01, batch 16, clip 5, maximum 40 epochs, patience 8,
session dropout 0.4. Internal GRU dropout is zero so CUDA resume replays exactly.
GPU resume checks for GRU, Tomris and Fusion recovered bitwise-identical weights.
The earlier TCN and Fusion gate/scale ablations use seed 0, lr=0.001 and their
matched lr=0.001 full controls. Memory ablation compares Fusion with the original
TCN and has fewer parameters; that capacity difference is disclosed.

## Representation comparison

The [compaction plan](../experiments/compaction-2026.json) trains the same width-96
two-layer GRU on float20, int8_20 and int8_80 views, using seed 20261009, lr=0.003,
maximum 30 epochs and patience 8. All views start from the original 10 ms floats;
20/80 ms bins are means of two/eight original bins. Int8 uses scale-10 rounding and
clipping. Normalization is fitted separately on each training view. This is a fixed
budget comparison, with optimization/context differences explicitly relevant.

## Reproduce and hand off

The public checkout already contains frozen metadata. Preparation protects existing
outputs, so rebuild into a fresh directory and point a copy of the plan there:

```powershell
uv sync --locked
uv run --frozen python -m paralysis_pipeline.voice --archive 'C:\path\t15_neural_data.zip' --out artifacts/voice-source-new --overrides datasets/voice2026/cue-corrections.json
$experimentPlan = Get-Content experiments/tomris-fusion-2026.json -Raw | ConvertFrom-Json
$experimentPlan.data = 'artifacts/voice-source-new/full'
$experimentPlan.splits = 'artifacts/voice-source-new/splits/splits.csv'
$experimentPlan.metadata = 'artifacts/voice-source-new/metadata/trials.csv'
[System.IO.File]::WriteAllText((Join-Path (Get-Location) 'artifacts/fusion-new-plan.json'), ($experimentPlan | ConvertTo-Json -Depth 100), [System.Text.UTF8Encoding]::new($false))
uv run --frozen python -m paralysis_pipeline.pipeline train --config artifacts/fusion-new-plan.json --out artifacts/fusion-new --device cpu
uv run --frozen python -m paralysis_pipeline.pipeline compare --selection artifacts/fusion-new/selection.json --controls tomris-fusion-s0-lr0.001 --data artifacts/voice-source-new/full --splits artifacts/voice-source-new/splits/splits.csv --metadata artifacts/voice-source-new/metadata/trials.csv --out artifacts/fusion-new-final
```

Use the same preparation for the original TCN and compaction plans; copy each plan
and change the same three paths. Use fresh training/final directories for each.
If `datasets/voice2026/full/` is already prepared locally, the registered plans work
directly without rebuilding. Never overwrite a completed selection or final ledger.

CUDA uses the separate official environment described in the
[environment guide](legacy-model-method.md), with `--device cuda`. `--resume --only`
supports independent workers, and `select` collects completed results under locks.

Metrics are corpus edit errors/reference tokens, including boundaries, with
substitution/insertion/deletion counts and per-trial JSONL. Paired session bootstraps
keep within-day dependence; they describe uncertainty for this participant rather
than population-level clinical outcomes. There is no word/language-model decoder,
so WER and actual communication accuracy are not inferred from PER.

Histories, validation selection, frozen hashes and trial-level outputs provide Arda's
article/reporting inputs. Earlier 2025 pilots remain archived independently.
