# Kıraç and Davut task verification

Verified on **2026-10-09**, Windows / Python 3.14.6 / RTX 4060 Laptop GPU.
The main study **actually trains on the May 2026 T15 neural release**; it is not
just a source catalogue. Kıraç and Davut's implementation, registered experiments
and validation tasks in the README are complete. Article writing, the article
reporting module, article charts and existing CI maintenance remain Arda's work.
(Later handoffs: Davut implemented the reporting module and its charts in #32; Kıraç
leads the LaTeX article draft, and article editing and review are shared by Kıraç,
Arda and Davut. See the README's Team responsibilities.)

The instructor's minimum year means **dataset publication**, preferably 2026.
The publisher lists the neural archive only in its May 08, 2026 version; the initial
May 14, 2025 version contains the control experiment. The paper is from 2025,
and these recordings are from 2023–2024. These dates are explicitly distinguished.

## Responsibility to evidence

| Owner | Assigned work | Evidence |
|---|---|---|
| Davut | Suitable source, license and limitations | Complete 26,158,469,306-byte Dryad neural ZIP matches pinned SHA-256; publisher version 441124/file 4750565. CC0 neural data, separate dictionary/reference-code licenses, cue-derived targets and one-participant limitations are documented. |
| Davut | Data loading and validation | `voice.py` validates MATLAB participant/session/bin metadata, aligned time × 256 feature types and cues; `VoiceDataset` validates all 37 prepared session schemas and identities. The published voice weights are never imported. |
| Davut | Preprocessing and representations | Every one of 8,489 trials and all four views match independent reconstruction from source MATLAB floats. Original meaningful cue text is preserved. There are zero CTC-infeasible trials, 39 clipped values at 20 ms and five at 80 ms. |
| Davut | Splits and validation strategy | Chronological whole sessions: 25 train / six validation / six test. Counts 5,118 / 1,496 / 1,750; 125 sentence/pronunciation overlaps excluded. Both forms of overlap are audited independently. |
| Davut | Train-only preparation and bounded access | Pipeline normalization and vocabulary fit train only; held-out days use pooled training statistics and identity adapters. Four precomputed views share IDs; lazy access and a bounded HDF5 cache avoid eager full-data loading. Publisher causal preprocessing is disclosed separately. |
| Davut | Reproduction and integrity | Source, prepared input, metadata and split hashes are pinned; changed values/tables fail before experimentation. New CSV attributes preserve digest bytes on Windows/Linux. Fresh-directory reproduction commands protect existing outputs. |
| Davut | Earlier data/supplementary handoff | All 45 historical compact sessions/9,498 labelled trials were audited against 86 raw HDF5 files. Both supplementary pickle hashes were verified before conversion; four CSVs match after LF/CRLF normalization. Historical source discrepancies remain documented. |
| Kıraç | Fresh models and integration | GRU, causal Tomris-Preview and causal Tomris-Fusion train from random initialization on the 2026 release. Three-seed comparisons, a close parameter-count control, gate/scale ablations and a disclosed memory/capacity comparison are complete. |
| Kıraç | Training, tuning and recovery | All 31 registered runs completed: 14 original-TCN, 14 Fusion/control, three representations. Rates/checkpoints use validation only. CPU interruption regressions and synthetic CUDA GRU/TCN/Fusion recovery reproduce identical weights (maximum difference zero). |
| Kıraç | Frozen final evaluation | 21 checkpoints decoded the same 1,750 IDs / 42,321 tokens once per checkpoint. Independent audit recomputes all 36,750 prediction rows, metadata joins, Levenshtein distances, edit counts, corpus PER and paired session bootstrap intervals without rerunning decoding. |
| Kıraç | Review fixes and reporting interface | Durable epoch-zero/last checkpoints, recoverable best publication, validated completion state, selection locks, finite decoding and denominator checks are covered. JSONL retains `trial_id`, session, reference, hypothesis and counts for Arda's joins. |

## Measured outcomes and boundaries

The [2026 results](tomris-2026-results.md) publish all seeds, selected rates, epochs,
edit counts, parameter counts, matched component controls, representation comparison
and confidence intervals. The close-parameter GRU mean PER is **49.6530%** versus
**50.8235%** for Fusion; original width-96 GRU is **48.8670%** versus **51.3039%**
for Preview. These experiments do not support an accuracy-superiority claim.
Component effects are single-seed findings; bootstrap uncertainty concerns six
sessions of this participant, not a clinical population.

References are canonical pronunciations of cues, not acoustic phone annotations.
No word/language-model decoder or measured online latency supports WER or communication
benefit claims. The source is BrainGate, not Neuralink. The new release shares 25
collection dates with the older source; none of the new test rows matches an older
session/cue pair, but this remains the same participant rather than a new cohort.

The [public audit record](evidence/voice-2026-audit.json) pins completed runs,
checkpoints, final prediction files, counts and paired intervals; the
[validation table](evidence/voice-2026-validation.csv) includes all candidate rates.
Full local histories, predictions, raw-source audits and package checks are retained
under `artifacts/voice-2026*/`. Raw arrays, model weights and per-trial predictions
remain ignored by Git. This is the implementation/evaluation handoff, not Arda's article.

## Preservation and verification

The original before/after inventory confirms **248 protected files unchanged**,
including historical inputs, metadata, splits and completed experiment artifacts.
The [2025 pilot results](tomris-2025-results.md) remain historical evidence under
their original acquisition-date restriction; that restriction is not the instructor's
publication-year condition and is not applied to the new study.

Latest full local suite: **249 passed**, two opt-in network tests skipped,
**96.78% branch-inclusive coverage**. The two real-release network checks passed
separately during the review. Ruff lint/format, wheel/sdist builds, isolated wheel
installation, installed 2026 adapter and installed Fusion inference passed.
The wheel retains the third-party license notice. Real 2026 source conversion and
all experiment results were audited separately from synthetic unit/integration tests.

```sh
uv sync --locked
uv run --frozen pytest --cov --cov-report=term-missing
uv run --frozen ruff check .
uv run --frozen ruff format --check .
uv build --no-sources
```

The [2026 model guide](model-2026-method.md#reproduce-and-hand-off) gives preparation,
training and final comparison commands. Remote CI is reported separately on
[PR #10](https://github.com/Gestusition/paralysis-machine-learning-pipeline/pull/10);
local experiments are not presented as CI-trained models. The PR remains unmerged.

Publisher: [May 2026 neural release](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f).

## Legacy cleanup and all-model comparison check (2026-11-27)

Davut's follow-up tasks ([issue #28](https://github.com/Gestusition/paralysis-machine-learning-pipeline/issues/28))
were checked on macOS / Python 3.14.

- The legacy 2025 `b2t25` dataset, its builder, downloader, raw/supplementary/scope
  modules, their tests and the five 2025 experiment plans are removed. Compact-format
  tests now build a small synthetic dataset in `tests/conftest.py`; `representations.py`
  and the compact reader stay because the 2026 pipeline uses them.
- `python -m paralysis_pipeline.download` replaces the GitHub-release downloader. It fetches
  `t15_neural_data.zip` from Dryad, checks size and SHA-256 against `source.json`, resumes
  interrupted downloads and, with `--prepare`, requires the prepared files, metadata and
  splits to equal the frozen digests. Unit tests cover it with a fake server; the real
  26 GB download was not repeated.
- Tomris-Hybrid `decode-A1/decoded.jsonl` from the `results-hybrid-test` release covers
  exactly the 1,750 frozen test IDs. Its `ids_digest` is `05c20ad6…5dc56`, equal to the
  `test_ids_sha256` of the `primary` (GRU, Tomris-Preview), `fusion` (GRU-112,
  Tomris-Fusion) and `compaction` comparisons in the
  [audit record](evidence/voice-2026-audit.json), with the same 42,321 reference tokens.
  The README results table therefore compares all four model families on one test set.
  The recomputed system PER (6.5476%) equals the released `metrics.json`.
- Earlier baseline checkpoints were not re-decoded here: their predictions and the
  prepared 2026 data are not in a release, and the archive needs 26 GB of free disk.
  Equality of test IDs and token counts is checked from the frozen ledgers instead.
- Bootstrap intervals for Tomris-Hybrid are in
  [tomris-hybrid-results.md](tomris-hybrid-results.md#track-a1-causal-unlabelled-context--main-track).
