import json

import pytest
import torch

from paralysis_pipeline.evaluate import edit_counts, greedy_decode, summarize, write_evaluation


@pytest.mark.parametrize(
    ("ref", "hyp", "expected"),
    [
        ([], [], (0, 0, 0, 0)),
        ([1, 2], [], (2, 0, 0, 2)),
        ([], [1, 2], (2, 0, 2, 0)),
        ([1, 2], [1, 3], (1, 1, 0, 0)),
        ([1, 2, 3], [2, 3, 4], (2, 0, 1, 1)),
    ],
)
def test_edit_counts(ref, hyp, expected):
    counts = edit_counts(ref, hyp)
    assert tuple(counts.values()) == expected


def test_greedy_collapse_order_and_lengths():
    paths = torch.tensor([[1, 1, 0, 1, 2, 0], [0, 2, 2, 3, 3, 4]])
    logits = torch.nn.functional.one_hot(paths, 41).float()
    assert greedy_decode(logits, torch.tensor([6, 3])) == [[1, 1, 2], [2]]


def test_corpus_per_not_average_trial_per_and_reporting(tmp_path):
    records = [
        {"trial_id": "a", "n_reference": 1, **edit_counts([1], [])},
        {"trial_id": "b", "n_reference": 9, **edit_counts([1] * 9, [1] * 9)},
    ]
    summary = summarize(records)
    assert summary["per"] == 0.1
    write_evaluation(tmp_path / "out", summary, records)
    assert json.loads((tmp_path / "out/metrics.json").read_text())["per"] == 0.1
    assert len((tmp_path / "out/predictions.jsonl").read_text().splitlines()) == 2
    with pytest.raises(FileExistsError):
        write_evaluation(tmp_path / "out", summary, records)
    for invalid in ([], records + records, [{"trial_id": "a", "n_reference": 0}]):
        with pytest.raises(ValueError):
            summarize(invalid)
