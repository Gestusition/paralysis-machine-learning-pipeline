# Verified 2026-release experiment results

The complete May 2026 T15 neural release was used for fresh training: 37 sessions,
8,489 trials, 5,118 train / 1,496 validation / 1,750 test / 125 overlap exclusions.
Every evaluated checkpoint decoded the same **1,750 test IDs and 42,321 reference
tokens**, including word boundaries. Lower corpus PER is better.

Targets are cue-derived canonical CMUdict phones, not acoustic annotations.
See the [protocol](model-2026-method.md) and [dataset guide](../datasets/voice2026/README.md).
All learning rates/checkpoints were selected on validation before decoding.
The TCN comparison completed first; its validation results motivated Fusion.
No architecture or rate was changed in response to the final test results.

## Three-seed architecture comparisons

| Comparison | Seed | Model | Selected lr | Epoch | Validation PER | Test PER | Errors / tokens | Parameters |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| fusion | 0 | GRU-CTC | 0.001 | 15 | 41.3005% | 47.0570% | 19915 / 42321 | 240,809 |
| fusion | 0 | Tomris-Fusion | 0.003 | 17 | 43.5259% | 50.8684% | 21528 / 42321 | 237,201 |
| fusion | 1 | GRU-CTC | 0.001 | 11 | 42.5969% | 50.7479% | 21477 / 42321 | 240,809 |
| fusion | 1 | Tomris-Fusion | 0.003 | 11 | 43.5693% | 50.4879% | 21367 / 42321 | 237,201 |
| fusion | 2 | GRU-CTC | 0.001 | 17 | 43.0078% | 51.1543% | 21649 / 42321 | 240,809 |
| fusion | 2 | Tomris-Fusion | 0.001 | 10 | 44.4526% | 51.1141% | 21632 / 42321 | 237,201 |
| primary | 0 | GRU-CTC | 0.001 | 11 | 42.2797% | 48.6496% | 20589 / 42321 | 191,785 |
| primary | 0 | Tomris-Preview | 0.003 | 11 | 46.6985% | 51.4709% | 21783 / 42321 | 181,329 |
| primary | 1 | GRU-CTC | 0.001 | 16 | 43.6172% | 49.3301% | 20877 / 42321 | 191,785 |
| primary | 1 | Tomris-Preview | 0.003 | 10 | 45.1441% | 50.8187% | 21507 / 42321 | 181,329 |
| primary | 2 | GRU-CTC | 0.001 | 8 | 42.0651% | 48.6213% | 20577 / 42321 | 191,785 |
| primary | 2 | Tomris-Preview | 0.003 | 9 | 45.7581% | 51.6221% | 21847 / 42321 | 181,329 |

| Model / comparison | Mean test PER | Sample SD across three seeds |
|---|---:|---:|
| gru112 | 49.6530% | 2.2574 percentage points |
| tomris-fusion | 50.8235% | 0.3155 percentage points |
| gru | 48.8670% | 0.4013 percentage points |
| tomris-preview | 51.3039% | 0.4269 percentage points |

Fusion has **237,201 parameters versus 240,809** for its width-112 GRU control
(1.50% fewer). Fusion mean PER is worse by **1.1704 percentage points**.
The original width-96 GRU has 191,785 parameters versus 181,329 for Tomris-Preview;
Preview mean PER is worse by **2.4369 points**. Neither comparison supports
an accuracy-superiority claim. The width-96 GRU has the lowest reported mean,
but architecture selection must not be revised using these test results.

## Paired session uncertainty

Differences below are candidate minus baseline PER in percentage points.
Negative favors the candidate. Each interval uses 2,000 paired session resamples
(seed 0), preserving all trials in each of the six held-out sessions.

| Comparison | Seed | Delta PER | Session bootstrap 95% interval |
|---|---:|---:|---:|
| tomris-fusion vs gru112 | 0 | +3.8113 | [+1.1089, +6.8461] |
| tomris-fusion vs gru112 | 1 | -0.2599 | [-0.7843, +0.3311] |
| tomris-fusion vs gru112 | 2 | -0.0402 | [-0.9027, +1.1144] |
| tomris-preview vs gru | 0 | +2.8213 | [+1.9278, +3.9067] |
| tomris-preview vs gru | 1 | +1.4886 | [+0.1498, +2.8153] |
| tomris-preview vs gru | 2 | +3.0009 | [+1.6576, +4.6914] |

## Matched component controls

These controls all use seed 0 and lr=0.001; their full controls are retained even
when another rate won validation selection. They are single-seed analyses.

| Full control | Candidate ablation | Test PER | Delta versus full | 95% interval |
|---|---|---:|---:|---:|
| tomris-fusion-s0-lr0.001 | Full | 49.6657% | — | — |
| tomris-fusion-s0-lr0.001 | fusion-no-gates | 51.6316% | +1.9659 | [+1.0177, +2.9234] |
| tomris-fusion-s0-lr0.001 | fusion-single-scale | 52.0569% | +2.3912 | [+2.0433, +2.7456] |
| tomris-fusion-s0-lr0.001 | tomris-preview-s0-lr0.001 | 52.5058% | +2.8402 | [+2.0262, +3.5777] |
| tomris-preview-s0-lr0.001 | Full | 52.5058% | — | — |
| tomris-preview-s0-lr0.001 | tomris-no-gates | 53.9803% | +1.4744 | [+0.3407, +2.4640] |
| tomris-preview-s0-lr0.001 | tomris-single-scale | 50.6911% | -1.8147 | [-2.5085, -1.1739] |

In this matched Fusion run, removing gates or multiple dilation scales increases
error. Removing GRU memory also increases error, but reduces parameter count
by 55,872, so memory and capacity effects are confounded. In the original TCN,
single-scale convolution improves PER; the multiscale effect is architecture-dependent.
Disabled-gate modules remain instantiated, so the no-gates parameter count includes
unused gate weights. These exploratory intervals have no multiple-comparison correction.

## Float and compact representations

Same width-96 GRU, seed 20261009, lr=0.003, maximum 30 epochs, patience 8.
Each view has its own train-fitted statistics and the same trial assignments.

| View | Best epoch | Epochs run | Validation PER | Test PER | Errors / tokens |
|---|---:|---:|---:|---:|---:|
| float20 | 11 | 19 | 55.1480% | 57.4301% | 24305 / 42321 |
| int8_20 | 15 | 23 | 56.2116% | 59.1692% | 25041 / 42321 |
| int8_80 | 5 | 13 | 46.0525% | 50.5068% | 21375 / 42321 |

| Change | Delta PER | Paired session 95% interval |
|---|---:|---:|
| float20 → int8_20 | +1.7391 | [+0.2461, +2.9533] |
| int8_20 → int8_80 | -8.6624 | [-10.2610, -7.3695] |

This compares one seed and a fixed optimization budget, not convergence-matched
models. Sampling resolution changes context length and optimization behavior.
Integer storage uses one quarter of float32 feature bytes; the 80 ms view also
reduces frame count by about four relative to 20 ms. Actual gzip/file sizes depend
on values and short tails. Clipping affects 39 values at 20 ms and five at 80 ms.

## Evidence and limits

The [machine-readable audit](evidence/voice-2026-audit.json) retains all 31 validation
runs, the 21 evaluated checkpoint hashes, prediction-file hashes, corpus counts
and paired intervals. [All validation settings](evidence/voice-2026-validation.csv)
are published, including rates that did not win selection.
Independent audits recomputed 36,750 prediction records without rerunning neural
test decoding and confirmed 248 protected original files remain unchanged.

Data come from one participant; six test sessions do not establish population
or clinical generalization. The new release shares 25 collection dates with
the older Brain-to-Text source; 4,855 rows share a session/cue pair, while none
of the 1,750 new test rows matches such a pair in the older metadata.
No external/pretrained checkpoint initializes these models. This is not an
independent participant cohort or a deployed communication system.
High PER, cue-derived targets, no word/language-model decoder and no measured
online latency preclude WER, real-time benefit or state-of-the-art claims.
The source is BrainGate, not Neuralink. Earlier 2025 results remain separate.
