# Verified experiment evidence

> Historical experiments using different subsets of the eligible 2025 neural release.
> The instructor's year rule concerns dataset publication, not the recording dates.
> Current methodology: [Tomris-Preview guide](model-method.md).

Experiments started on 2026-10-08 on Windows, Python 3.14.6, NumPy 2.5.3,
PyTorch 2.10.0+cu128 and an NVIDIA RTX 4060 Laptop GPU (8 GB).
All scores below use greedy CTC decoding and corpus PER, including word-boundary
tokens. Settings were committed before final test decoding. This is one participant
and one training seed per experiment, not a clinical or state-of-the-art comparison.

## Compaction pilot: same original raw trials, fixed training budget

Source archive: Dryad file 4150350, 11,051,034,483 bytes, verified SHA-256
`fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5`.
The official browser download flow resolved the direct API/browser-validation errors.
86 labelled train/val HDF5 files were extracted separately into `brain-to-text-25/raw`.
The existing 45 compact HDF5 files, split CSV and trial metadata were checked against
their pre-experiment SHA-256 records and were unchanged. The existing review GRU
checkpoint was retained.

Plan: [`experiments/compaction.json`](../experiments/compaction.json). The three existing
mini sessions provide 474 train and 96 validation trials. Final evaluation has **59
test trials and 1,665 reference tokens**, from **two** sessions: 35 trials from
`t15.2023.08.13` and 24 from `t15.2024.03.08`. The third selected session provides no
eligible test trials under these existing standard assignments.

Every representation uses a freshly trained, 89,641-parameter GRU: hidden 64, two
layers, seed 20261008, batch 16, AdamW learning rate 0.003, weight decay 0.01,
dropout 0.1, session dropout 0.2, clip norm 5 and at most 15 epochs (all ran 15).
Normalization is fitted separately on each representation's train partition. Checkpoint
selection uses validation PER only. No language model or extra time stride is used.

| Input representation | Selected epoch | Validation PER | Test errors / reference tokens | Test PER |
|---|---:|---:|---:|---:|
| Original float, 20 ms | 15 | 70.2857% | 1,098 / 1,665 | 65.9459% |
| int8, 20 ms (scale 10) | 15 | 74.6555% | 1,202 / 1,665 | 72.1922% |
| int8, 80 ms (4-bin average, scale 10) | 11 | 56.8067% | 814 / 1,665 | 48.8889% |

Paired differences are candidate minus reference, so negative values favor the candidate:

| Contrast | PER difference | Session-bootstrap 95% interval |
|---|---:|---:|
| int8 20 ms minus float 20 ms | +6.2462 percentage points | [+2.7027, +8.8358] pp |
| int8 80 ms minus float 20 ms | −17.0571 percentage points | [−20.9979, −11.6643] pp |
| int8 80 ms minus int8 20 ms | −23.3033 percentage points | [−29.8337, −14.3670] pp |

These are seeded 2,000-resample paired bootstraps over just **two session clusters**.
They are descriptive intervals with very limited independent sampling units, not
strong population-level evidence. They do not include uncertainty from training seeds.

The 80 ms model performs better in this fixed-budget pilot. This does **not** establish
that compaction is lossless, generally beneficial, or accuracy-preserving over all 45
sessions. The 20 ms models selected their final allowed epoch and were still improving;
the experiment is not a convergence-matched comparison. Quantization changes the
optimization trajectory as well as the inputs. Temporal averaging changes sequence
length and optimization difficulty. Small sample size, one seed and the high absolute
PER further limit interpretation. Training budgets or hyperparameters were not changed
in response to these test results. A confirmatory study needs a prospectively defined
budget/seed design and a fresh hold-out before any test-driven changes.

Audit identifiers:

| Artifact | SHA-256 |
|---|---|
| Fixed test trial IDs | `222b3a27a71552371dc38e7329a2241f20c776f6edfefba3a49e6f8b1e681e37` |
| Float20 selected checkpoint | `5d2b5e1a4bdfab81d33e547de778d91e7f3eac79212b2518b3f58d021ae725c2` |
| Int8_20 selected checkpoint | `f111c4aab6d9ba397575538c6f7b55686efcc01a0d483155ea1613063d942988` |
| Int8_80 selected checkpoint | `b53a97634a66e005cbfa86a055840c1c92912c881ed7985bc97dc6f74e371e11` |

Local evidence: `artifacts/compaction-20261008/{plan,selection}.json`, each run's
`summary.json`, `history.json` and `best.pt`, and
`artifacts/compaction-final-20261008/comparison.json`, per-model `metrics.json` and
`predictions.jsonl`. These generated artifacts and weights remain git-ignored. The
third contrast is calculated from the existing predictions, without rerunning decoding.

## Full-data architecture comparison

The precommitted [`experiments/standard.json`](../experiments/standard.json) uses
7,243 train, 703 validation and 1,264 test trials; 288 trials are excluded by Davut's
existing split protocol, not dropped by a model. Two learning rates select the GRU and
ASG-CTC configurations on validation only. Fixed-setting no-gates and single-scale
ablations examine the proposed components. This plan was fixed before compaction test
decoding; its automatic validation-only selection does not consume pilot results.

The historical full-data comparison completed on 1,264 test trials: GRU PER 26.6835%,
ASG-CTC PER 27.0918% (one seed). Its 2023-2025 inputs violate the subsequently clarified
course scope; these are archival results, not approved Tomris-Preview evidence. Local
ledger: `artifacts/standard-final-20261008/comparison.json`. Current 2025-only results
are in [the approved result report](tomris-2025-results.md).
