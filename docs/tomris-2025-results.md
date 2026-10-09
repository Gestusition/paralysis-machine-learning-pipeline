# Tomris-Preview: verified 2025-only results

Recordings: 2025-01-10 through 2025-04-13. Separate block/sentence-safe split: 407 train, 250 validation, 122 test, 57 excluded eligible trials. No older weights or neural records were used. All models decoded the same 122 test IDs and 3,517 reference tokens, including word boundaries.

## Three-seed primary comparison

Learning rate was selected within each seed from 0.001/0.003 using validation PER only. All seeds are reported. Lower PER is better.

| Seed | Model | Selected lr | Epoch | Validation PER | Test PER | Errors / tokens | Parameters |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | GRU | 0.003 | 39 | 63.0049% | 65.3966% | 2300 / 3517 | 92,713 |
| 0 | Tomris-Preview | 0.003 | 27 | 62.9916% | 66.1928% | 2328 / 3517 | 53,617 |
| 1 | GRU | 0.003 | 32 | 53.2329% | 56.3548% | 1982 / 3517 | 92,713 |
| 1 | Tomris-Preview | 0.003 | 26 | 68.5909% | 70.0881% | 2465 / 3517 | 53,617 |
| 2 | GRU | 0.001 | 32 | 50.1266% | 56.3833% | 1983 / 3517 | 92,713 |
| 2 | Tomris-Preview | 0.003 | 24 | 61.4318% | 64.1740% | 2257 / 3517 | 53,617 |

| Model | Mean test PER | Sample SD across three seeds |
|---|---:|---:|
| GRU | 59.3783% | 5.2121 percentage points |
| Tomris-Preview | 66.8183% | 3.0063 percentage points |

Tomris has 53,617 parameters versus 92,713 for GRU (42.17% fewer), but its mean PER is worse by 7.4401 percentage points. This experiment does not validate an accuracy-improvement claim. Absolute error rates are high; these models are research previews, not demonstrated communication systems.

## Matched ablations

The control is seed-0 Tomris at lr=0.001, not whichever learning rate won primary selection. These controls are single-seed results.

| Model | Test PER | Difference versus matched control | Session-bootstrap 95% interval |
|---|---:|---:|---:|
| Full Tomris control | 67.1026% | 0 | reference |
| tomris-no-gates | 64.9133% | -2.1894 pp | [-3.1904, -1.3245] pp |
| tomris-single-scale | 63.7475% | -3.3551 pp | [-4.9985, -1.8303] pp |

Removing gates or multiscale dilation improved the matched control in this scope. The proposed components are not supported as beneficial by this pilot. No model/hyperparameter change was made after test decoding. A further design needs a prospectively defined evaluation, rather than tuning on these results.

Intervals use 2,000 paired whole-session bootstrap resamples (seed 0), with only five test sessions. They describe conditional session sampling for one participant, not participant-level generalization or seed uncertainty.

## Audit and limits

Fixed test ID SHA-256: `fa6703ff6e0969c20af79df8ad726682b48b310fc8a4669a6369737a05dcda4f`.

| Evaluated checkpoint | SHA-256 |
|---|---|
| gru-s0-lr0.003 | `3fedd5ed99563aecbb3c563976258e5247604bad223b3dde40ef079da4a27667` |
| tomris-preview-s0-lr0.003 | `c7fce1b4b9a421932c22ee1824f64aab55c75af94f0ab80c96bcf97b10c08937` |
| gru-s1-lr0.003 | `5ee201a0fbc33d19428912d7153a9ddd4c87c9e93fc3cad7678273cb99071457` |
| tomris-preview-s1-lr0.003 | `577086da5a926f75ec4ebda8d657c784b6b4bf53f6a6dc06a1d20ca2eda490de` |
| gru-s2-lr0.001 | `34bf5fa89361954902a53df4a2b653298d6a2152a5d4c6bf25a4828c4db11785` |
| tomris-preview-s2-lr0.003 | `c399bcab76e67f7d04a49c9cad756f10438d6ad6e9ae88bccae54e940edcab52` |
| tomris-preview-s0-lr0.001 | `45d122cbef38261c44c15507a526023888b57757f41b56a2adfa053b18642fb0` |
| tomris-no-gates | `64932df6eea8152cd2e06f6ed1d83a59e760fcbba60d25a2796948ee98145907` |
| tomris-single-scale | `37819fd529d3ab5518e029710112695b3600cc2284faf9e96e601db001e65361` |

Local evidence is retained under `artifacts/tomris-preview-2025-20261009/`, `artifacts/tomris-final-2025-20261009/` and `artifacts/tomris-final-summary.json`. Each checkpoint was decoded once. JSONL outputs carry trial_id for joins to Davut metadata. Weights and generated predictions remain git-ignored.

Some official-val trials were scored in an earlier pilot with a different recording subset. Thus this is not an untouched hold-out across the whole project history. New weights and preprocessing use only the declared 2025 scope; parameter selection uses validation only. Small training data, one participant, five test sessions, a fixed budget and provided 80 ms int8 features limit the findings. No WER, clinical benefit or state-of-the-art result is claimed. The instructor's minimum dataset publication year is 2025; the six-session restriction is this pilot's design.

Related 2026-release typing metadata is registered separately; its 2025 acquisition dates satisfy the date rule, but raw typing arrays are not acquired/trained. No verified compatible 2026-recorded speech data was included.

## Compaction: approved 2025-only scope

Each representation used the same 407/250/122 split, 3,517 test reference tokens, freshly trained width-64 two-layer GRU, seed 20261009, lr=0.003, dropout=0.2, batch 16, maximum 30 epochs and patience 8. Input-dependent normalization was fitted on train only.

| Representation | Selected epoch | Validation PER | Test errors / tokens | Test PER |
|---|---:|---:|---:|---:|
| float20 | 21 | 74.6034% | 2648 / 3517 | 75.2914% |
| int8_20 | 24 | 73.8035% | 2647 / 3517 | 75.2630% |
| int8_80 | 30 | 61.1518% | 2258 / 3517 | 64.2024% |

| Contrast | PER difference | Paired session-bootstrap 95% interval |
|---|---:|---:|
| int8_20 vs float20 | -0.0284 pp | [-1.6367, +1.1147] pp |
| int8_80 vs float20 | -11.0890 pp | [-12.6029, -9.4345] pp |
| int8_80 vs int8_20 | -11.0606 pp | [-12.6071, -9.2294] pp |

The int8_20/float20 difference is one edit in this run and its interval crosses zero. The 80 ms representation performs better in this fixed-budget pilot. Neither result proves losslessness, equivalence or generally better compaction: representation changes affect optimization, temporal context and sequence length; this is one seed, one participant and five eligible test sessions. The 80 ms model selected its final allowed epoch, so convergence is not matched. No trial was silently dropped.

The test-ID digest matches the primary comparison. Each of these three checkpoints was decoded once. An initial command accidentally referenced the original split; the provenance guard rejected it before a final directory or test predictions existed, then the explicit scoped split was supplied. The corrected reproduction command is in the model guide.

Local ledger: `artifacts/compaction-final-2025-20261009/comparison.json`; training plan/selection and histories: `artifacts/compaction-2025-20261009/`. All generated outputs are preserved and git-ignored.
