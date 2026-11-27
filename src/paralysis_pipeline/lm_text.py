"""Build a large, leak-filtered word n-gram LM once and share it as one file.

Two steps, both on the machine with the most RAM:

* ``fetch`` streams documents from a public text corpus (default: the FineWeb
  ``sample-10BT`` subset, ODC-By 1.0), splits them into sentences, normalizes them with
  the same rule as the leakage check and keeps short, fully pronounceable sentences.
* ``build`` adds the training cue sentences, removes **every exact normalized val/test
  sentence**, caps the vocabulary, prunes rare n-grams and saves a compact LM file whose
  provenance (sources, hashes, filter counts) travels inside it.

Decoding then needs only the saved file: ``decode_eval --lm-model``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path

import cmudict

from paralysis_pipeline.decode import EOS, UNK, Lexicon, NGramLM, word_pronunciation
from paralysis_pipeline.decode_eval import read_tables
from paralysis_pipeline.split import normalize_sentence

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def clean_sentences(
    text: str,
    pronounceable: Callable[[str], bool],
    *,
    min_words: int = 3,
    max_words: int = 25,
) -> Iterator[str]:
    """Normalized sentences of ``text`` with only pronounceable, digit-free words."""
    for raw in _SENTENCE_END.split(text):
        sentence = normalize_sentence(raw)
        words = sentence.split()
        if not min_words <= len(words) <= max_words:
            continue
        if any(any(c.isdigit() for c in w) or not pronounceable(w) for w in words):
            continue
        yield sentence


def write_sentences(
    documents: Iterable[str],
    out: Path,
    limit: int,
    pronounceable: Callable[[str], bool],
    *,
    log=print,
) -> dict:
    """Write up to ``limit`` cleaned sentences, one per line; returns counts and hash."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    out.parent.mkdir(parents=True, exist_ok=True)
    digest, written, read = hashlib.sha256(), 0, 0
    temporary = out.with_suffix(out.suffix + ".tmp")
    # newline="\n": identical bytes, and therefore identical hashes, on every OS.
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for document in documents:
            read += 1
            for sentence in clean_sentences(document, pronounceable):
                file.write(sentence + "\n")
                digest.update(sentence.encode() + b"\n")
                written += 1
                if written % 100_000 == 0:
                    log(json.dumps({"documents": read, "sentences": written}))
                if written >= limit:
                    break
            if written >= limit:
                break
    temporary.replace(out)
    return {"documents": read, "sentences": written, "sha256": digest.hexdigest()}


def _sentences(
    sentences: Mapping[str, str],
    assignment: Mapping[str, str],
    text_files: Sequence[Path],
) -> Iterator[str]:
    for tid, sentence in sentences.items():
        if assignment.get(tid) == "train":
            yield sentence
    for path in text_files:
        with path.open(encoding="utf-8") as file:
            yield from file


def filtered_stream(
    sentences: Mapping[str, str],
    assignment: Mapping[str, str],
    text_files: Sequence[Path],
    report: dict,
) -> Iterator[list[str]]:
    """Training cues plus text files, minus exact normalized val/test sentences.

    Fills ``report`` with kept/removed counts and the filtered-text hash as it streams.
    """
    banned = {
        normalize_sentence(s) for t, s in sentences.items() if assignment.get(t) in ("val", "test")
    }
    digest, kept, removed = hashlib.sha256(), 0, 0
    for raw in _sentences(sentences, assignment, text_files):
        sentence = normalize_sentence(raw)
        if not sentence:
            continue
        if sentence in banned:
            removed += 1
            continue
        kept += 1
        digest.update(sentence.encode() + b"\n")
        yield sentence.split()
    report.update(
        kept=kept,
        removed_heldout_matches=removed,
        heldout_sentences=len(banned),
        filtered_text_sha256=digest.hexdigest(),
    )


def build(
    sentences: Mapping[str, str],
    assignment: Mapping[str, str],
    text_files: Sequence[Path],
    out: Path,
    *,
    order: int = 3,
    vocabulary_size: int = 30_000,
    min_count: int = 2,
    lexicon_source: Mapping | None = None,
    overrides: Mapping | None = None,
) -> dict:
    """Two streaming passes: word frequencies, then a capped, pruned KN model."""
    if out.exists():
        raise FileExistsError(f"{out} already exists")
    source = dict(lexicon_source or cmudict.dict())
    source.update({w: [list(p)] for w, p in (overrides or {}).items()})
    first: dict = {}
    frequency: Counter = Counter()
    for words in filtered_stream(sentences, assignment, text_files, first):
        frequency.update(words)
    training_words = {
        w for t, s in sentences.items() if assignment.get(t) == "train" for w in s.split()
    }
    ranked = [w for w, _ in frequency.most_common() if word_pronunciation(w, source)]
    vocabulary = set(ranked[:vocabulary_size]) | {
        w for w in training_words if word_pronunciation(w, source)
    }
    second: dict = {}
    lm = NGramLM(order).fit(
        filtered_stream(sentences, assignment, text_files, second),
        min_count=min_count,
        vocabulary=vocabulary,
    )
    if first != second:  # pragma: no cover - the inputs changed between passes
        raise RuntimeError("LM text changed between the two passes")
    lexicon = Lexicon.build(lm.vocabulary - {EOS, UNK}, source)
    provenance = first | {
        "lm_order": order,
        "min_count": min_count,
        "vocabulary_size": vocabulary_size,
        "lexicon_words": len(lexicon),
        "lexicon_sha256": lexicon.digest(),
        "n_grams": lm.n_grams,
        "extra_text": [
            {"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in text_files
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    lm.save(out, provenance)
    return provenance


def load_model(
    path: Path, lexicon_source: Mapping | None = None, overrides: Mapping | None = None
) -> tuple[Lexicon, NGramLM, dict]:
    """Saved LM file -> (lexicon rebuilt with the frozen rule, LM, provenance)."""
    lm, provenance = NGramLM.load(path)
    words = lm.vocabulary - {EOS, UNK}
    lexicon = Lexicon.build(words, lexicon_source or cmudict.dict(), overrides)
    if provenance.get("lexicon_sha256") not in (None, lexicon.digest()):
        raise ValueError("lexicon rebuilt from the LM file differs from the recorded one")
    return lexicon, lm, provenance | {"lm_file": Path(path).name}


def _documents(
    dataset: str, config: str, split: str, field: str
) -> Iterator[str]:  # pragma: no cover
    # Network access; needs `uv pip install datasets` in the environment.
    from datasets import load_dataset  # type: ignore[import-not-found]

    for row in load_dataset(dataset, config, split=split, streaming=True):
        yield row[field]


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI wiring
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch", help="stream and clean public text")
    fetch.add_argument("--out", type=Path, required=True)
    fetch.add_argument("--sentences", type=int, default=3_000_000)
    fetch.add_argument("--dataset", default="HuggingFaceFW/fineweb")
    fetch.add_argument("--config", default="sample-10BT")
    fetch.add_argument("--split", default="train")
    fetch.add_argument("--field", default="text")
    make = commands.add_parser("build", help="leak-filtered, capped, pruned LM file")
    make.add_argument("--text", type=Path, nargs="*", default=[])
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--order", type=int, default=3)
    make.add_argument("--vocabulary-size", type=int, default=30_000)
    make.add_argument("--min-count", type=int, default=2)
    make.add_argument(
        "--metadata", type=Path, default=Path("datasets/voice2026/metadata/trials.csv")
    )
    make.add_argument("--splits", type=Path, default=Path("datasets/voice2026/splits/splits.csv"))
    make.add_argument(
        "--overrides", type=Path, default=Path("datasets/voice2026/cue-corrections.json")
    )
    args = parser.parse_args(argv)  # fmt: skip
    if args.command == "fetch":
        lexicon = cmudict.dict()
        report = write_sentences(
            _documents(args.dataset, args.config, args.split, args.field),
            args.out,
            args.sentences,
            lambda w: w in lexicon,
        )
        report |= {"dataset": args.dataset, "config": args.config, "split": args.split}
        args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    sentences, assignment = read_tables(args.metadata, args.splits)
    corrections = json.loads(args.overrides.read_text(encoding="utf-8"))
    provenance = build(
        sentences,
        assignment,
        args.text,
        args.out,
        order=args.order,
        vocabulary_size=args.vocabulary_size,
        min_count=args.min_count,
        overrides=corrections.get("pronunciations", {}),
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":  # pragma: no cover
    main()
