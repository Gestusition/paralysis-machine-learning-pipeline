"""D3: n-best rescoring of the lexicon + n-gram decoder with a small local causal LLM.

``nbest`` runs the D2 search (settings frozen from a validation ``decode_eval``
``metrics.json``) and keeps up to ``n`` distinct word sequences per trial, each with its
acoustic and n-gram scores and its frozen-rule phonemes. ``score`` adds a sentence
log-probability from a Hugging Face causal LM and picks, per trial, the candidate with
the highest ``acoustic + lm_weight * ngram + word_bonus * words + llm_weight * llm``.
Weights and the text format are tuned on every fourth validation trial and then scored
on all of them; the test split only reads frozen settings.

Leakage note: the n-gram LM and lexicon are filtered of val/test sentences, but the
pretraining text of a public LLM cannot be filtered. This is reported with every D3
result. LLM rescoring is a standard method and not a contribution.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from paralysis_pipeline import decode_eval
from paralysis_pipeline.decode import lexicon_nbest, words_to_phonemes
from paralysis_pipeline.evaluate import edit_counts
from paralysis_pipeline.hybrid_train import verify_frozen_plan

FORMATS = ("plain", "sentence")
GRID = {
    "lm_weight": (0.5, 1.0, 1.5, 2.0),
    "word_bonus": (0.0, 1.0, 2.0, 3.0, 4.0),
    "llm_weight": (0.0, 0.25, 0.5, 0.75, 1.0, 1.5),
}


def sentence_text(words: Sequence[str], text_format: str) -> str:
    if text_format not in FORMATS:
        raise ValueError(f"text format must be one of {FORMATS}")
    text = " ".join(words)
    if text_format == "plain":
        return text
    return text[:1].upper() + text[1:] + "."


def _nbest_one(job: tuple[np.ndarray, dict, int, int]) -> list[dict]:
    log_probs, settings, n, beam = job
    lexicon = decode_eval._STATE["lexicon"]
    hypotheses = lexicon_nbest(
        log_probs, lexicon, decode_eval._STATE["lm"], beam=beam,
        blank_penalty=settings["blank_penalty"], lm_weight=settings["lm_weight"],
        word_bonus=settings["word_bonus"],
    )  # fmt: skip
    return [
        {
            "words": list(h.words),
            "acoustic": h.acoustic,
            "ngram": h.lm,
            "phonemes": words_to_phonemes(h.words, lexicon.pronunciations),
        }
        for h in hypotheses[:n]
    ]


def build_nbest(
    records: Sequence[dict],
    posteriors: dict[str, np.ndarray],
    sentences: dict[str, str],
    settings: dict,
    n: int,
    *,
    lexicon=None,
    lm=None,
    workers: int = 1,
    lm_file: Path | None = None,
    overrides: dict | None = None,
    beam: int = 32,
) -> list[dict]:
    if n < 1:
        raise ValueError("n must be positive")
    jobs = [(posteriors[r["trial_id"]], settings, n, beam) for r in records]
    if workers > 1:
        init, init_args = (
            (decode_eval._init_file, (lm_file, overrides)) if lm_file
            else (decode_eval._init, (lexicon, lm))
        )  # fmt: skip
        with ProcessPoolExecutor(workers, initializer=init, initargs=init_args) as pool:
            outputs = list(pool.map(_nbest_one, jobs, chunksize=8))
    else:
        decode_eval._init(lexicon, lm)
        outputs = [_nbest_one(job) for job in jobs]
    return [
        {
            "trial_id": r["trial_id"],
            "session": r["session"],
            "track": r.get("track"),
            "reference": r["reference"],
            "reference_words": sentences[r["trial_id"]].split(),
            "greedy_errors": r["errors"],
            "candidates": candidates,
        }
        for r, candidates in zip(records, outputs, strict=True)
    ]


class LLMScorer:  # pragma: no cover - needs transformers and model weights
    """Natural-log sentence probability under a causal LM, with an EOS term."""

    def __init__(
        self, name: str, device: str = "cpu", batch_size: int = 64, dtype: str = "float32"
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype))
        self.model.to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.start = self.tokenizer.bos_token_id
        if self.start is None:
            self.start = self.tokenizer.eos_token_id
        self.end = self.tokenizer.eos_token_id

    def __call__(self, texts: Sequence[str]) -> list[float]:
        torch = self.torch
        scores = []
        for begin in range(0, len(texts), self.batch_size):
            chunk = texts[begin : begin + self.batch_size]
            encoded = [
                [self.start, *self.tokenizer(t, add_special_tokens=False)["input_ids"], self.end]
                for t in chunk
            ]
            width = max(map(len, encoded))
            ids = torch.full((len(encoded), width), self.end, dtype=torch.long)
            mask = torch.zeros((len(encoded), width), dtype=torch.long)
            for row, tokens in enumerate(encoded):
                ids[row, : len(tokens)] = torch.tensor(tokens)
                mask[row, : len(tokens)] = 1
            ids, mask = ids.to(self.device), mask.to(self.device)
            with torch.inference_mode():
                logits = self.model(input_ids=ids, attention_mask=mask).logits.float()
            log_probs = logits[:, :-1].log_softmax(-1)
            picked = log_probs.gather(-1, ids[:, 1:, None]).squeeze(-1) * mask[:, 1:]
            scores.extend(picked.sum(-1).tolist())
        return scores


def add_llm_scores(
    rows: Sequence[dict],
    scorer: Callable[[Sequence[str]], list[float]],
    text_format: str,
    *,
    cache: Path | None = None,
    chunk: int = 4096,
) -> int:
    """Store ``llm_<format>`` on every candidate; each distinct sentence is scored once.

    With ``cache`` (a JSON lines file of ``[text, score]``) finished chunks survive an
    interrupted run and are not scored again.
    """
    texts = sorted({sentence_text(c["words"], text_format) for r in rows for c in r["candidates"]})
    table: dict[str, float] = {}
    if cache is not None and cache.exists():
        with cache.open(encoding="utf-8") as file:
            for line in file:
                try:
                    text, value = json.loads(line)
                except json.JSONDecodeError:  # a line cut short by a power loss
                    continue
                table[text] = value
    if cache is not None and cache.exists() and cache.stat().st_size:
        with cache.open("rb") as file:
            file.seek(-1, 2)
            torn = file.read(1) != b"\n"
        if torn:
            with cache.open("a", encoding="utf-8") as file:
                file.write("\n")
    missing = [t for t in texts if t not in table]
    for begin in range(0, len(missing), chunk):
        part = missing[begin : begin + chunk]
        scores = scorer(part)
        table.update(zip(part, scores, strict=True))
        if cache is not None:
            with cache.open("a", encoding="utf-8") as file:
                for text, value in zip(part, scores, strict=True):
                    file.write(json.dumps([text, value]) + "\n")
    for row in rows:
        for candidate in row["candidates"]:
            candidate[f"llm_{text_format}"] = table[sentence_text(candidate["words"], text_format)]
    return len(texts)


def choose(candidates: Sequence[dict], settings: dict) -> dict | None:
    key = f"llm_{settings['text_format']}"

    def total(c: dict) -> float:
        value = c["acoustic"] + settings["lm_weight"] * c["ngram"]
        value += settings["word_bonus"] * len(c["words"])
        if settings["llm_weight"]:
            value += settings["llm_weight"] * c[key]
        return value

    return max(candidates, key=lambda c: (total(c), c["words"]), default=None)


def score_rows(rows: Sequence[dict], settings: dict) -> tuple[dict, list[dict]]:
    totals = dict.fromkeys(("tokens", "greedy", "system", "oracle", "words", "word_errors"), 0)
    decoded = []
    for row in rows:
        best = choose(row["candidates"], settings)
        phonemes = best["phonemes"] if best else []
        words = best["words"] if best else []
        counts = edit_counts(row["reference"], phonemes)
        word_counts = edit_counts(row["reference_words"], words)
        oracle = min(
            (edit_counts(row["reference"], c["phonemes"])["errors"] for c in row["candidates"]),
            default=len(row["reference"]),
        )
        totals["tokens"] += len(row["reference"])
        totals["greedy"] += row["greedy_errors"]
        totals["system"] += counts["errors"]
        totals["oracle"] += oracle
        totals["words"] += len(row["reference_words"])
        totals["word_errors"] += word_counts["errors"]
        decoded.append({"trial_id": row["trial_id"], "session": row["session"],
                        "reference": row["reference"], "system": phonemes, "words": words,
                        "reference_words": row["reference_words"],
                        "system_errors": counts["errors"],
                        "word_errors": word_counts["errors"]})  # fmt: skip
    if not totals["tokens"]:
        raise ValueError("no reference phonemes to score")
    metrics = {
        "n_trials": len(rows),
        "n_reference": totals["tokens"],
        "neural_per": totals["greedy"] / totals["tokens"],
        "system_per": totals["system"] / totals["tokens"],
        "oracle_per": totals["oracle"] / totals["tokens"],
        "wer": totals["word_errors"] / max(1, totals["words"]),
        "settings": dict(settings),
    }
    return metrics, decoded


def tune_rows(
    rows: Sequence[dict], formats: Sequence[str], grid: dict = GRID, every: int = 4
) -> tuple[dict, list[dict]]:
    """Lowest system PER on every ``every``-th trial; ties go to the earlier grid point."""
    subset = list(rows[::every])
    trials = []
    names = list(grid)
    for text_format in formats:
        for values in itertools.product(*(grid[n] for n in names)):
            settings = {"text_format": text_format, **dict(zip(names, values, strict=True))}
            metrics, _ = score_rows(subset, settings)
            trials.append({k: metrics[k] for k in ("settings", "system_per", "wer")})
    best = min(trials, key=lambda m: m["system_per"])
    return best["settings"], trials


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _check_test(args) -> None:
    if args.split == "test":
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        try:
            verify_frozen_plan(plan)
        except ValueError as error:
            raise SystemExit(str(error)) from error


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wiring
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    nbest = commands.add_parser("nbest")
    nbest.add_argument("--runs", type=Path, nargs="+", required=True)
    nbest.add_argument("--lm-model", type=Path, required=True)
    nbest.add_argument("--decode-settings", type=Path, required=True,
                       help="validation decode_eval metrics.json (blank/LM/bonus)")  # fmt: skip
    nbest.add_argument("--n", type=int, default=32)
    nbest.add_argument("--beam", type=int, default=32)
    nbest.add_argument("--workers", type=int, default=4)
    score = commands.add_parser("score")
    score.add_argument("--nbest", type=Path, required=True, help="nbest output directory")
    score.add_argument("--llm", default="HuggingFaceTB/SmolLM2-360M")
    score.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    score.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    score.add_argument("--formats", nargs="+", choices=FORMATS, default=list(FORMATS))
    score.add_argument("--settings-from", type=Path, help="validation metrics.json (test only)")
    for name, values in GRID.items():
        score.add_argument("--" + name.replace("_", "-"), type=float, nargs="+",
                           default=list(values), help=f"validation grid for {name}")  # fmt: skip
    for command in (nbest, score):
        command.add_argument("--split", choices=("val", "test"), required=True)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--plan", type=Path,
                             default=Path("experiments/tomris-hybrid-2026.json"))  # fmt: skip
    nbest.add_argument("--metadata", type=Path,
                       default=Path("datasets/voice2026/metadata/trials.csv"))  # fmt: skip
    nbest.add_argument("--splits", type=Path, default=Path("datasets/voice2026/splits/splits.csv"))
    nbest.add_argument("--overrides", type=Path,
                       default=Path("datasets/voice2026/cue-corrections.json"))  # fmt: skip
    args = parser.parse_args(argv)
    _check_test(args)
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a fresh output directory")
    if args.command == "nbest":
        records, posteriors = decode_eval.load_runs(args.runs)
        sentences, assignment = decode_eval.read_tables(args.metadata, args.splits)
        if {assignment.get(r["trial_id"]) for r in records} != {args.split}:
            raise SystemExit(f"evaluation directories do not hold {args.split} trials only")
        overrides = json.loads(args.overrides.read_text(encoding="utf-8")).get("pronunciations", {})
        decode_metrics = json.loads(args.decode_settings.read_text(encoding="utf-8"))
        if decode_metrics.get("split") != "val":
            raise SystemExit("--decode-settings must come from a validation decode_eval run")
        settings = decode_metrics["settings"]
        lexicon = lm = None
        if args.workers <= 1:
            from paralysis_pipeline.lm_text import load_model

            lexicon, lm, _ = load_model(args.lm_model, overrides=overrides)
        rows = build_nbest(
            records, posteriors, sentences, settings, args.n, lexicon=lexicon, lm=lm,
            workers=args.workers, lm_file=args.lm_model, overrides=overrides, beam=args.beam,
        )  # fmt: skip
        args.out.mkdir(parents=True)
        _write_jsonl(args.out / "nbest.jsonl", rows)
        info = {"split": args.split, "runs": [str(r) for r in args.runs], "n": args.n,
                "beam": args.beam,
                "search_settings": settings, "lm_model": str(args.lm_model),
                "language_model": decode_metrics.get("language_model")}  # fmt: skip
        (args.out / "nbest.json").write_text(json.dumps(info, indent=2) + "\n", "utf-8")
        baseline, _ = score_rows(rows, settings | {"llm_weight": 0.0, "text_format": "plain"})
        print(json.dumps(baseline, indent=2))
        return
    info = json.loads((args.nbest / "nbest.json").read_text(encoding="utf-8"))
    if info["split"] != args.split:
        raise SystemExit("n-best split differs from --split")
    rows = _read_jsonl(args.nbest / "nbest.jsonl")
    if args.split == "test":
        if args.settings_from is None:
            raise SystemExit("test scoring needs --settings-from a validation metrics.json")
        frozen = json.loads(args.settings_from.read_text(encoding="utf-8"))
        if frozen.get("split") != "val":
            raise SystemExit("--settings-from must be a validation result")
        settings, formats = frozen["settings"], [frozen["settings"]["text_format"]]
    else:
        settings, formats = None, args.formats
    scorer = LLMScorer(args.llm, args.device, dtype=args.dtype)
    tag = "".join(ch if ch.isalnum() or ch in ".-" else "_" for ch in args.llm)
    distinct = {
        f: add_llm_scores(rows, scorer, f, cache=args.nbest / f"llm-{tag}-{args.dtype}-{f}.jsonl")
        for f in formats
    }
    tuning = None
    if settings is None:
        search = {name: tuple(getattr(args, name)) for name in GRID}
        settings, tuning = tune_rows(rows, formats, search)
    metrics, decoded = score_rows(rows, settings)
    no_llm, _ = score_rows(rows, info["search_settings"] | {"llm_weight": 0.0,
                                                           "text_format": "plain"})  # fmt: skip
    metrics |= {
        "split": args.split,
        "track": rows[0].get("track") if rows else None,
        "success": 1 - metrics["system_per"],
        "d2_system_per_same_nbest": no_llm["system_per"],
        "llm": args.llm,
        "llm_distinct_sentences": distinct,
        "llm_leakage": "LLM pretraining text is not filtered of val/test sentences",
        "nbest": str(args.nbest),
        "search_settings": info["search_settings"],
        "language_model": info.get("language_model"),
    }
    args.out.mkdir(parents=True)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", "utf-8")
    if tuning is not None:
        (args.out / "tuning.json").write_text(json.dumps(tuning, indent=2) + "\n", "utf-8")
    _write_jsonl(args.out / "decoded.jsonl", decoded)
    print(json.dumps({k: v for k, v in metrics.items() if k != "language_model"}, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
