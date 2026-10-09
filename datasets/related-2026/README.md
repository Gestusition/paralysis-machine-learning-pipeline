# Related 2026 release: intracortical typing BCI

This is a separate, **metadata-only** related dataset registration. The raw neural
arrays have not been acquired or used to train Tomris-Preview. The official release
is dated **2026-01-12**, while the six included T18 typing sessions were **recorded in 2025**.
They satisfy the 2025+ acquisition-date rule; they are not labelled as 2026 recordings.

Source: [Dryad dataset and session table](https://datadryad.org/dataset/doi:10.5061/dryad.cz8w9gjjk).
Publisher metadata confirms CC0-1.0 and pins the Data.zip size and SHA-256 in
`manifest.json`. `typing-sessions.csv` contains all six 2025 T18 typing sessions and their
1,471 trials, calculated from the published block table. Older T17/T18 sessions and the
separate handwriting task are excluded from this registered subset.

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

The archive includes older sessions as well. Verification alone does not approve all
of its records for use: an eventual loader must enforce the included 2025+ session
allowlist. No compatible, open, **2026-recorded** speech dataset was verified in this
targeted search. Other 2026 releases checked are documented in the model guide.
