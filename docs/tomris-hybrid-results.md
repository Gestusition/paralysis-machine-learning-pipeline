# Tomris-Hybrid results (validation only)

Registered plan: [`experiments/tomris-hybrid-2026.json`](../experiments/tomris-hybrid-2026.json).
Design and gates: [tomris-hybrid-design.md](tomris-hybrid-design.md).
The test split has **not** been decoded. Every number below is validation, and the
same validation split also selected the checkpoint, so it is mildly optimistic.

## Stage 1: GRU control with the Hybrid recipe

Run `s1-gru-recipe-s0` (seed 0) tests whether the recipe alone improves the old GRU:
global standardization, float20 input with a causal physical patch embedding to 80 ms,
seeded augmentation with synthetic day transforms, EMA, recency-weighted sampling.
It has no DSE, no MGSM, no articulatory head, no intermediate CTC and no blank
calibration.

| Item | Value |
|---|---|
| Backbone | 4-layer GRU, width 416 |
| Parameters | 4,585,609 |
| Input | `voice2026-float20`, patch kernel 14 / stride 4 |
| Budget | 50,000 steps max, batch 32, AdamW lr 1e-3, warmup 1,000, cosine, wd 0.05, EMA 0.999 |
| Selection | validation greedy PER of EMA weights every 1,000 steps, patience 10 |
| Best step / steps run | 35,000 / 45,000 (early stop) |
| **Validation greedy PER** | **21.32%** (success ≈ 78.7%) |
| Reference: best previous GRU (`gru112-s0-lr0.001`), validation | 41.29% |
| Hardware / time | RTX 4060 Ti, torch 2.10.0+cu128, ~0.92 s/step (~11.5 h) |
| `best.pt` SHA-256 | `513ff208d0d864c2c1466fdbccb945a14ca7b32d4686048790e887460a17c292` |
| Train / val ID SHA-256 | `bd8cdc75…0334` / `54d9840a…cbfe` |

**Gate 1 (validation neural PER ≤ 33%): passed.** The recipe alone halves the
validation error of the previous GRU. This is one seed. Seeds 1 and 2 and the
architecture comparisons (stages 2–3) are still pending, so no claim about Tomris-Hybrid
itself follows from this run.

The 90% target (system PER ≤ 10% on test, track A1) is not reached and has not been
measured. The next steps are the full Tomris-Hybrid run (`hybrid-s0`), lexicon + LM
decoding on validation and the remaining seeds.

## Sharing the checkpoint

Weights are not committed to Git. They are published as a prerelease asset
`model-s1-gru-recipe-s0`, together with `summary.json` and `history.json`:

```sh
gh release download model-s1-gru-recipe-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts/tomris-hybrid/s1-gru-recipe-s0
```

Check the downloaded `best.pt` against the SHA-256 above.
