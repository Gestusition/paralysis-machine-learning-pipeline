# Kıraç and Davut task verification

Verified locally on **2026-10-09**, Windows / Python 3.14.6. All implementation and
experiment tasks assigned to Kıraç and Davut in the README are complete within the
documented pilot scope. The instructor's minimum year applies to **dataset publication**;
the 2025-07-03 neural release qualifies, and its older recordings are eligible.
The completed six-session pilot remains frozen. Article writing, the article reporting module and
CI maintenance remain assigned to Arda.

## Responsibility to evidence

| Owner | Assigned work | Evidence |
|---|---|---|
| Davut | Dataset source, license and limitations | Dryad publisher/API metadata reconfirm CC0 and the pinned raw archive size/SHA-256. Acquisition dates and the separate typing task are documented. |
| Davut | Data loading and schema/label validation | All 45 compact sessions and 9,498 labelled trials cross-check against 86 raw HDF5 files, including identity, sentence, targets and lengths. Lazy indexing validates schema without reading neural arrays; loading validates array values. |
| Davut | Splitting and validation strategy | Original standard/chronological assignments pass complete block/sentence leakage checks. Duplicate/invalid split rows, unknown partitions and tables changed after indexing are rejected. The separate 2025 split remains 407 train / 250 val / 122 test / 57 excluded. |
| Davut | Preprocessing fitted on train only | Behavioral tests prove train-only streaming statistics and stable session indices. Raw-to-compact values match the declared four-bin averaging and scale-10 quantization exactly: zero clipped values and zero CTC-infeasible trials at stride 1. |
| Davut | Reproducible acquisition and bounded access | Live release tests verify the pinned sizes/digests and ranged ZIP stream. Installed full data pass file hashes; unexpected input files also invalidate installation. Lazy batching, file limits, memory reporting and interrupted-download repair are covered. |
| Davut | Supplementary conversion | Both publisher pickle sizes/SHA-256 values are verified before conversion. All four regenerated CSVs match existing tables after LF/CRLF normalization. The documented day-76 aggregate/detail mismatch remains preserved. |
| Kıraç | Fresh models and 2025 scope integration | GRU and Tomris models, masking/causality, unknown-session fallback and known-signal learning are covered. Scope tests prove older neural trials never enter scoped model fitting/training/test decoding. |
| Kıraç | Training, tuning and checkpoint selection | All 14 registered primary runs and three compaction runs are complete. Both CPU architectures recover identical weights after first-epoch and checkpoint-publication interruptions. Selection locks workers and verifies summaries against durable stopping state, history, checkpoint and train/val membership. |
| Kıraç | Frozen final comparison and evaluation | Nine primary/control and three compaction checkpoint hashes match existing final ledgers. Their recorded predictions reproduce PER/edit counts and paired session bootstraps on the same 122 IDs / 3,517 tokens. Final prediction references join to dataset metadata. |
| Kıraç | Reproduction and handoff to reporting | `compare --selection` verifies validation winners under locks and permits only registered matched controls. JSONL retains `trial_id`, session, targets, predictions and edit counts for Arda's joins. Public commands appear in the model guide. |

## Independent data and result audit

The audit verified the original raw archive SHA-256
`fb828fa7ef937aca405d6912addc876f6747f75a8a1711f6d2052aacf34ec5b5` and every compact
trial's actual feature transformation. Maximum observed quantization error was
0.05000019 SD (float32 rounding), consistent with the documented 0.05 SD bound.
Original standard counts remain 7,243 train / 703 val / 1,264 test / 288 excluded.

The primary mean test PER remains **59.3783% for GRU** and **66.8183% for Tomris**.
Compaction PER remains **75.2914% float20**, **75.2630% int8_20** and **64.2024%
int8_80**. These findings and scientific limits are unchanged in
[the measured results](tomris-2025-results.md). Test decoding was not repeated:
metrics were recomputed from the frozen prediction records.

The before/after inventory confirms **248 protected data/experiment files unchanged**,
including original metadata/splits, compact/raw inputs and the audited completed
training/final artifacts. Independent local evidence is retained under
`artifacts/pr10-completion-audit/`: source metadata, preserved hashes, `results.json`,
`final-checks.json`, logs, rebuilt supplementary CSVs and package distributions.
Generated predictions, models and raw sources remain ignored by Git.

Publisher sources: [speech dataset](https://datadryad.org/dataset/doi:10.5061/dryad.dncjsxm85),
[pinned speech file metadata](https://datadryad.org/api/v2/versions/374060/files),
[typing dataset](https://datadryad.org/dataset/doi:10.5061/dryad.cz8w9gjjk).

## Regression fixes and checks

The review exposed gaps beyond the original passing suite: duplicate split rows,
malformed lazy headers, unrecorded installed inputs, inconsistent completed summaries,
unlocked selection, interrupted initial/checkpoint publication, nonfinite decoding and
misaligned bootstrap denominators. Focused regressions reproduce these cases and verify
their rejection/recovery. The GPU environment command now includes the required file lock
dependency; the installed training package is also checked independently of the source tree.

Final local validation: **232 tests passed**, two opt-in network tests skipped in the
default suite, **97.75% branch-inclusive coverage**. The two live release tests passed
separately. Ruff lint/format, wheel/sdist build, isolated installed-wheel smoke test,
training-module imports and installed dependency checks passed. New interruption
regressions ran on CPU for both architectures; existing GPU/CPU experiment artifacts
were audited without retraining or repeating held-out decoding.

```sh
uv sync --locked
uv run --frozen pytest --cov --cov-report=term-missing
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv build --no-sources
```

To run the two separate live release checks in PowerShell:

```powershell
$env:B2T25_LIVE = '1'
uv run --frozen pytest -q tests/test_download_live.py
Remove-Item Env:B2T25_LIVE
```

The [model guide](model-method.md) includes complete primary and compaction reproduction
commands. Existing completed experiment directories and final ledgers are retained;
choose fresh output paths for a new prospectively defined experiment.
