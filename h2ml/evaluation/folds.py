"""
h2ml/evaluation/folds.py

Per-fold make-up of a CV run: rows, and rows of what a fold's score depends on (the rarer
class for classification, non-zero rows for regression), on each side of every fold, and for
year-grouped or space-time CV which spatial fold and years each fold holds out. Small or
single-class folds make fold scores noisy (AUC is undefined on a single-class fold), so this
is the first thing to look at when fold scores spread widely.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from h2ml.core.base import TaskType
from h2ml.core.cv_result import CVResult


def count_label(task_type: TaskType) -> str:
    """Column suffix of fold_summary's counted rows: "rarer" (classification) or "nonzero" (regression)."""
    return "rarer" if task_type == TaskType.CLASSIFICATION else "nonzero"


def _counted_mask(y: np.ndarray, task_type: TaskType) -> np.ndarray:
    """Rows of the rarer class of y (classification) or the non-zero rows (regression)."""
    if task_type == TaskType.CLASSIFICATION:
        classes, counts = np.unique(y, return_counts=True)
        return y == classes[counts.argmin()]
    return y != 0


def _fold_axes(splitter: Any) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Per-row spatial fold, year group and year of the splitter's axes (None where it has none)."""
    if splitter is None:
        return None, None, None
    years_axis = getattr(splitter, "years", splitter)  # SpaceTimeSplitter → its year axis
    spatial_axis = getattr(splitter, "spatial", splitter)
    return (
        getattr(spatial_axis, "_fold_of_sample", None),
        getattr(years_axis, "group_id_", None),
        getattr(years_axis, "year_", None),
    )


def fold_summary(splitter: Any, cv_result: CVResult, y: np.ndarray, task_type: TaskType) -> pd.DataFrame:
    """
    One row per CV fold of cv_result.

    Columns:
        Fold
        Spatial_fold      spatial fold held out (spatial and space-time splitters)
        Year_group        year group held out (year-grouped and space-time CV)
        Years             years the fold's test rows span, e.g. "2015-2018"
        Group_years       years the whole year group spans
        Test_rows, Train_rows
                          rows on each side of the fold
        Test_rarer, Train_rarer
                          classification: rows of y's rarer class — presences for most
                          targets, absences when presences are the majority (ties: class 0)
        Test_nonzero, Train_nonzero
                          regression: rows with a non-zero target, whatever their share
        Single_class      classification: the test rows hold one class only, so AUC and
                          AUCPR are undefined on that fold

    Args:
        splitter:  The CV splitter the folds came from (PipelineResult.splitter), or None.
        cv_result: CVResult whose folds to describe (e.g. PipelineResult.best_cv_result).
        y:         Targets of the rows the CV ran on.
        task_type: TaskType of the run.
    """
    y = np.asarray(y)
    counted = _counted_mask(y, task_type)
    label = count_label(task_type)
    space, group, year = _fold_axes(splitter)
    rows = []
    for k, fold in enumerate(cv_result.folds):
        te, tr = fold.test_idx, fold.train_idx
        row: dict[str, Any] = {"Fold": k}
        if space is not None:
            row["Spatial_fold"] = int(space[te[0]])
        if group is not None and year is not None:
            row["Year_group"] = int(group[te[0]])
            row["Years"] = f"{year[te].min()}-{year[te].max()}"
            in_group = year[group == group[te[0]]]
            row["Group_years"] = f"{in_group.min()}-{in_group.max()}"
        row |= {
            "Test_rows": te.size,
            f"Test_{label}": int(counted[te].sum()),
            "Train_rows": tr.size,
            f"Train_{label}": int(counted[tr].sum()),
        }
        if task_type == TaskType.CLASSIFICATION:
            row["Single_class"] = np.unique(y[te]).size < 2
        rows.append(row)
    return pd.DataFrame(rows)
