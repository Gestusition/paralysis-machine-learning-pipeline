# Related 2026 releases

The instructor's recency requirement concerns **dataset publication/release year**:
at least **2025**, preferably **2026**. Earlier recording dates do not disqualify a
2026 dataset. The [current training data](../voice2026/README.md) use the T15 neural
release from 2026-05-08. The earlier Brain-to-Text six-session pilot is preserved.

## Speech datasets eligible by publication year

[`speech-candidates.json`](speech-candidates.json) pins the following publisher
metadata, CC0 licenses, archive sizes and SHA-256 values, checked on 2026-10-09:

| Source | Relevant release | Fit to this task | Current use |
|---|---|---|---|
| [Anarthric speech / T17](https://datadryad.org/dataset/doi:10.5061/dryad.vq83bk481) | 2026-03-04; recorded in 2024 | Intended speech with ALS/locked-in syndrome; MATLAB blocks and 10 ms bins, with sentence cues | Source verified; neural arrays not acquired/trained. Needs a T17 schema and target adapter for this T15 pipeline. |
| [Voice synthesis / T15](https://datadryad.org/dataset/doi:10.5061/dryad.2280gb64f) | Neural data added 2026-05-08; initial control release 2025-05-14 | Same participant; neural MATLAB data and cues | **Acquired, hash-verified and integrated** through `voice.py`. Fresh GRU/Tomris training uses this 2026 release with cue-derived phoneme targets. |

Both meet the year rule. T15 is now the main training source; its schema, feature layout,
target conversion and whole-session splits are documented in the
[dataset guide](../voice2026/README.md). The T17 candidate remains separate and untrained.

The [2026 long-term independent-use paper](https://www.nature.com/articles/s41591-026-04414-6)
provides figure/statistical data but states that independent-use neural signals and
speech transcripts cannot be shared for privacy. The
[2026 cursor update](https://datadryad.org/dataset/doi:10.5061/dryad.prr4xgxzq) concerns
a different primary task. These are related sources rather than training inputs.

## Intracortical typing metadata

This is a separate, **metadata-only** related dataset registration. The raw neural
arrays have not been acquired or used to train Tomris-Preview. The official release
is dated **2026-01-12**, while the six included T18 typing sessions were **recorded in 2025**.
The release satisfies the publication-year requirement. Recording dates describe the
selected subset; they are not an instructor-imposed eligibility restriction.

Source: [Dryad dataset and session table](https://datadryad.org/dataset/doi:10.5061/dryad.cz8w9gjjk).
Publisher metadata confirms CC0-1.0 and pins the Data.zip size and SHA-256 in
`manifest.json`. `typing-sessions.csv` contains all six 2025 T18 typing sessions and their
1,471 trials, calculated from the published block table. Older T17/T18 sessions and the
separate handwriting task are outside this registered subset. Their recording dates
alone do not disqualify them under the instructor's requirement.

The study concerns communication after paralysis through attempted finger movements
and typed characters. It provides related evidence for implanted BCI research, but
its task and targets differ from attempted-speech phoneme decoding. Consequently it
is kept separate from the main Tomris benchmark; raw typing trials are not silently
concatenated with speech trials. A future typing benchmark needs a separately validated
loader, feature layout, character head, splits and measured results.

Inspect the included metadata:

```sh
uv run --frozen python -m paralysis_pipeline.related --catalog datasets/related-2026/manifest.json
```

If the official archive is later acquired through Dryad's normal browser flow, verify
the publisher's pinned size and SHA-256 before any import:

```sh
uv run --frozen python -m paralysis_pipeline.related --catalog datasets/related-2026/manifest.json --archive /path/to/Data.zip
```

The archive includes other sessions as well. Each future experiment must explicitly
declare its participant/task/session scope; archive verification alone does not
establish schema compatibility or model performance.
