# Notes for Claude Code sessions

Speak Turkish with Arda. Run commands yourself; Arda prefers not to paste commands.

## Current work: Tomris-Hybrid (branch `tomris-hybrid-stage1`)

`feature/tomris-hybrid` points at the same history. Start every session with
`git switch tomris-hybrid-stage1` and `git pull`.

Read first: `docs/tomris-hybrid-results.md` (all measured numbers),
`docs/tomris-hybrid-design.md` (design, gates, novelty), `docs/tomris-hybrid-kurulum.md`
(Windows setup), `experiments/tomris-hybrid-2026.json` (registered runs).

### State (validation only; the test split has never been decoded)

| Step | Validation result |
|---|---|
| Stage 1 GRU, Hybrid recipe (`s1-gru-recipe-s0`) | greedy PER 21.32% |
| Tomris-Hybrid (`hybrid-s0`), track A1 | greedy PER 18.45% |
| + lexicon + training-sentence trigram LM | system PER 15.21% |
| + FineWeb trigram LM (`lm-fineweb-3gram`) | **system PER 14.42%, success 85.58%**, WER 23.21% (blank 1.0 / LM 1.5 / bonus 2.0) |

Target: success = 1 − system PER ≥ 90% on test, track A1. The validation gap is 4.4 points.

### Local machine (Arda's Windows PC)

- Project: `C:\Users\GHOST\Documents\paralysis-machine-learning-pipeline`
- GPU Python: `.\artifacts\.venv-gpu\Scripts\python.exe` (torch 2.10.0+cu128, RTX 4060 Ti
  8 GB, 32 GB RAM). `uv.lock` installs CPU torch; use this venv for GPU work.
- Prepared data: `artifacts\voice-source\full`; pass `--data artifacts\voice-source\full`.
- Checkpoints: `artifacts\tomris-hybrid\{s1-gru-recipe-s0,hybrid-s0}\best.pt`
- Validation outputs: `artifacts\tomris-hybrid-eval\*-val-A1`, decoding in
  `artifacts\tomris-hybrid-decode\*`; LM file `artifacts\lm\fineweb-3gram.json.gz`.
- These files are git-ignored; shared copies live in the releases listed in the results doc.

### Rules Arda asked for

- No Claude co-author or attribution lines in commits; commits are authored by Arda's
  configured git identity.
- No "claude" in branch names.
- Open a PR only when a measured test result reaches ≥ 90%, unless Arda asks otherwise;
  no merge into `main` for now.
- No new long (≈15 h) training runs.
- Keep the method novel: the contributions are the Day-State Encoder, the MGSM ladder,
  the articulator-factored head and the drift-calibrated blank. Beam search, the LM,
  augmentation and EMA are standard and are not claimed.
- Never decode the test split before `frozen_sha256` is set in the plan; tune everything
  on validation; report numbers as measured, never as targets reached.

### Open options (ask Arda which one)

A. LLM n-best rescoring of the lexicon + LM decoder (no new training): add n-best output
   to `decode.py`, score with a small local LM, tune its weight on validation.
B. Freeze the plan and decode the test split once; report the final result.
C. Open a PR that states the results as they are.
