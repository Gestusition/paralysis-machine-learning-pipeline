"""Packaging smoke test, also run against the built wheel in an isolated environment."""

from importlib import import_module
from importlib.metadata import distribution


def test_installed_distribution_exposes_importable_package() -> None:
    """The installed distribution must contain an importable, versioned public package."""
    installed = distribution("paralysis-machine-learning-pipeline")
    package = import_module("paralysis_pipeline")

    assert package.__version__ == installed.version
