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

Stage 1 is superseded by the full model below.

## Tomris-Hybrid, full model (`hybrid-s0`)

Run `hybrid-s0` (seed 0) is the full design: Day-State Encoder with FiLM + rank-4
remapping, drift-aware router, three MGSM stages, intermediate CTC with
self-conditioning, articulator-factored head with tier CTCs and drift-calibrated blank.
Same recipe as stage 1.

| Item | Value |
|---|---|
| Parameters | 5,314,883 |
| Best step / steps run | 47,000 / 50,000 (budget end, no early stop) |
| Speed | ~1.03 s/step on the RTX 4060 Ti |
| **Validation greedy PER, track A1** | **18.45%** (8,084 errors / 43,813 tokens) |
| Errors | 6,006 substitutions, 1,297 deletions, 781 insertions |
| Stage 1 GRU, same recipe, validation | 21.32% |
| `best.pt` SHA-256 (release `model-hybrid-s0`) | `193ddd73e09cf663b67c6e3a39105654b3e46f01a2990dd7f31f96da44cb416c` |

Hybrid is 2.87 points better than the stage 1 GRU on validation. This is **not yet the
registered architecture comparison**: one seed, and the parameter-matched `gru-control`
(same DSE and heads) has not been trained. Deletions, the dominant drift symptom of the
earlier models, are now 16% of errors; substitutions are 74%.

### Decoding on validation (`decode_eval`, track A1)

LM text: the 5,118 training sentences only, filtered of all 3,187 val/test sentences
(0 matches), `filtered_text_sha256 c27dc49d…6303`. Lexicon: 3,312 training words,
`lexicon_sha256 5e273ee1…0317`. Settings tuned on every fourth validation trial, then
scored on all 1,496.

| Decoder | PER | Success |
|---|---:|---:|
| D0 greedy (neural) | 18.45% | 81.5% |
| D1 prefix beam + blank penalty | 18.69% | 81.3% |
| **D2 lexicon + trigram KN LM (system)** | **15.37%** | **84.6%** |
| WER (D2) | 25.06% | — |

Selected settings: blank penalty 1.5, LM weight 1.5, word bonus 2.0. All three sit on
the edge of the first grid, so a wider grid was searched next (blank penalty
{1, 1.5, 2, 3}, LM weight {1.5, 2, 2.5, 3, 4}, word bonus {2, 3, 4, 6}):

| Decoding run (validation, A1) | System PER | Success | WER | Settings |
|---|---:|---:|---:|---|
| Hybrid, first grid | 15.37% | 84.63% | 25.06% | 1.5 / 1.5 / 2.0 |
| **Hybrid, wide grid** | **15.21%** | **84.79%** | **24.83%** | 1.5 / 2.0 / 6.0 |
| Hybrid + stage 1 GRU ensemble, wide grid | 15.43% | 84.57% | — | — |

The wider grid adds only 0.16 points and the ensemble with the weaker GRU adds
nothing, so decoding settings are no longer the bottleneck: the training-sentence LM
is. A large external-text LM (filtered of val/test sentences) is the next step. The 90% target
(system PER ≤ 10%) is **not reached**: the gap on validation is 5.2 points. The LM is
the weakest part: it knows only the training sentences, and 109 validation word types
are outside the training lexicon.



Weights are not committed to Git. Each checkpoint is a prerelease asset together with
its `summary.json` and `history.json`:

| Release | Run | `best.pt` SHA-256 |
|---|---|---|
| `model-s1-gru-recipe-s0` | stage 1 GRU | `513ff208…c292` |
| `model-hybrid-s0` | full Tomris-Hybrid | `193ddd73…416c` |

```sh
gh release download model-s1-gru-recipe-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts/tomris-hybrid/s1-gru-recipe-s0
gh release download model-hybrid-s0 --repo Gestusition/paralysis-machine-learning-pipeline --dir artifacts/tomris-hybrid/hybrid-s0
```

Check each downloaded `best.pt` against the SHA-256 above. The step-by-step setup guide
is [tomris-hybrid-kurulum.md](tomris-hybrid-kurulum.md).
