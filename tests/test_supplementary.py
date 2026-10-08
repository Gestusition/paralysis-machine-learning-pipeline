from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from paralysis_pipeline import supplementary


class _Payload:
    def __reduce__(self):
        return (os.system, ("echo unsafe",))


def test_safe_load_pickle_accepts_containers_and_arrays(tmp_path: Path) -> None:
    path = tmp_path / "ok.pkl"
    content = {"days": [1, 2], "ratings": np.arange(3), "nested": ({"a": 1.5},)}
    path.write_bytes(pickle.dumps(content))
    loaded = supplementary.safe_load_pickle(path)
    assert loaded["days"] == [1, 2]
    np.testing.assert_array_equal(loaded["ratings"], np.arange(3))
    assert loaded["nested"] == ({"a": 1.5},)


def test_safe_load_pickle_refuses_arbitrary_callables(tmp_path: Path) -> None:
    path = tmp_path / "bad.pkl"
    path.write_bytes(pickle.dumps(_Payload()))
    with pytest.raises(pickle.UnpicklingError, match="refusing"):
        supplementary.safe_load_pickle(path)


def test_parse_baseline_log_picks_earliest_best_step(baseline_dir: Path) -> None:
    batch, per, rows = supplementary.parse_baseline_log(baseline_dir / "training_log")
    assert (batch, per) == (4000, 0.1)
    assert rows == [
        {"session": "t15.2023.08.13", "log_split": "val", "per": 0.09},
        {"session": "t15.2023.08.13", "log_split": "test", "per": 0.11},
    ]


def test_parse_baseline_log_requires_validation_steps(tmp_path: Path) -> None:
    path = tmp_path / "log"
    path.write_text("t15.2023.08.13 val PER: 0.5\n")
    with pytest.raises(ValueError, match="no validation"):
        supplementary.parse_baseline_log(path)
