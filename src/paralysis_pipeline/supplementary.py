"""Supplementary Dryad files: the pretrained baseline log and the published pickles.

Pickles can execute code when loaded, so :func:`safe_load_pickle` only reconstructs
builtin containers and plain NumPy arrays and rejects every other class.
"""

from __future__ import annotations

import io
import pickle
import re
from pathlib import Path

_ALLOWED_GLOBALS = {
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "complex"),
    ("builtins", "slice"),
    ("collections", "OrderedDict"),
    ("numpy", "dtype"),
    ("numpy", "ndarray"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy._core.numeric", "_frombuffer"),
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def safe_load_pickle(path: Path | str) -> object:
    """Load a pickle containing only builtin containers, scalars and NumPy arrays."""
    data = Path(path).read_bytes()
    return _RestrictedUnpickler(io.BytesIO(data)).load()


_VAL_LINE = re.compile(r"Val batch (\d+): PER \(avg\): ([0-9.]+)")
_SESSION_LINE = re.compile(r"(t15\.\d{4}\.\d{2}\.\d{2}) (val|test) PER: ([0-9.]+)")


def parse_baseline_log(path: Path | str) -> tuple[int, float, list[dict[str, object]]]:
    """Return ``(batch, average PER, per-session rows)`` for the best validation step.

    Per-session rows keep the log's own labels (``val``/``test``) as ``log_split``.
    """
    steps: list[tuple[int, float, list[dict[str, object]]]] = []
    for line in Path(path).read_text().splitlines():
        if match := _VAL_LINE.search(line):
            steps.append((int(match[1]), float(match[2]), []))
        elif (match := _SESSION_LINE.search(line)) and steps:
            steps[-1][2].append(
                {"session": match[1], "log_split": match[2], "per": float(match[3])}
            )
    if not steps:
        raise ValueError(f"{path}: no validation steps found")
    return min(steps, key=lambda step: (step[1], step[0]))
