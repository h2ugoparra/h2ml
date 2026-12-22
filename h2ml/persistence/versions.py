"""
Package versions recorded with saved models and results (#132).

Fitted estimators are stored as joblib pickles, which depend on the library versions that
wrote them. Saves record those versions; loads compare them with the running ones and warn
before unpickling, so a failure that follows comes with its likely cause.
"""

from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Optional

from loguru import logger

# Packages whose objects end up in the pickles. Recorded when installed.
TRACKED_PACKAGES = ("h2ml", "scikit-learn", "numpy", "polars", "pandas", "lightgbm", "xgboost", "catboost")

# A difference in these is worth a warning; the rest are recorded for the experiment log.
CHECKED_PACKAGES = ("h2ml", "scikit-learn")

# (saved, running) pairs already warned about, so loading many models warns once.
_warned: set[tuple] = set()


def current_versions() -> dict[str, str]:
    """Versions of Python and of the installed TRACKED_PACKAGES."""
    found = {"python": platform.python_version()}
    for name in TRACKED_PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            pass
    return found


def write_versions(path: Path) -> None:
    """Write current_versions() as JSON to *path*."""
    path.write_text(json.dumps(current_versions(), indent=2), encoding="utf-8")


def read_versions(path: Path) -> Optional[dict]:
    """Versions written by write_versions, or None for saves made before they were recorded."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def check_versions(saved: Optional[dict], what: str) -> None:
    """
    Warn when *saved* differs from the running versions in h2ml or scikit-learn.

    Silent when *saved* is None (no record). Each distinct mismatch warns once per session.
    """
    if not saved:
        return
    running = current_versions()
    differ = [p for p in CHECKED_PACKAGES if p in saved and saved[p] != running.get(p)]
    if not differ:
        return
    key = tuple((p, saved[p], running.get(p)) for p in differ)
    if key in _warned:
        return
    _warned.add(key)
    was = ", ".join(f"{p} {saved[p]}" for p in differ)
    now = ", ".join(f"{p} {running.get(p, 'not installed')}" for p in differ)
    logger.warning(
        f"{what} was saved with {was}; running {now}. Its fitted models may fail to load or "
        "behave differently. If they do, install the saved versions or rerun the pipeline."
    )
