"""h2ml exposes its installed version, read from the package metadata."""

from importlib.metadata import version

import h2ml


def test_version_matches_installed_metadata():
    assert h2ml.__version__ == version("h2ml")
