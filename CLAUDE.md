# Notes for Claude Code sessions

Speak Turkish with Arda. Run commands yourself; Arda prefers not to paste commands.

## Current work: Tomris-Hybrid (branch `tomris-hybrid-stage1`)

`feature/tomris-hybrid` points at the same history. Start every session with
`git switch tomris-hybrid-stage1` and `git pull`.

Read first: `docs/tomris-hybrid-results.md` (all measured numbers),
`docs/tomris-hybrid-design.md` (design, gates, novelty), `docs/tomris-hybrid-kurulum.md`
(Windows setup), `experiments/tomris-hybrid-2026.json` (registered runs).

### Test result (decoded once, 2026-11-26, plan frozen at commit `048b467`)

- A1, `ft-hybrid-trainval-s0` (hybrid-s0 + 10k steps train+val, lr 3e-4) + D2:
  **test system PER 6.55%, success 93.45%**, WER 10.42%, greedy 9.71%.
- C, hybrid-s0 calibrated on 50 shots/day + D2: test system PER 16.20%, success 83.80%.
- Outputs in `artifacts\tomris-hybrid-test`. The test split must not be decoded again.
- Details: `docs/tomris-hybrid-results.md` "Test results".

### Earlier state (validation only)

| Step | Validation result |
|---|---|
| Stage 1 GRU, Hybrid recipe (`s1-gru-recipe-s0`) | greedy PER 21.32% |
| Tomris-Hybrid (`hybrid-s0`), track A1 | greedy PER 18.45% |
| + lexicon + training-sentence trigram LM | system PER 15.21% |
| + FineWeb trigram LM (`lm-fineweb-3gram`) | **system PER 14.42%, success 85.58%**, WER 23.21% (blank 1.0 / LM 1.5 / bonus 2.0) |

Target: success = 1 − system PER ≥ 90% on test, track A1; measured 93.45%.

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

### Next (ask Arda)

LLM n-best rescoring (`rescore.py`) and the test decoding are done. The measured A1 test
result is ≥ 90%, so a PR into `main` may be opened when Arda agrees; still no merge.
