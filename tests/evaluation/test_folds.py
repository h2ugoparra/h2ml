"""
tests/evaluation/test_folds.py

fold_summary: per-fold rows, rarer-class / non-zero rows, and the spatial fold / years each fold holds out.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold

from h2ml.core.base import TaskType
from h2ml.core.cv_result import CVResult, FoldResult
from h2ml.evaluation.folds import fold_summary
from h2ml.features.spatial_cv import SpaceTimeSplitter, SpatialBlockSplitter, YearGroupSplitter, season_years


def _cv(splitter, n: int, y: np.ndarray) -> CVResult:
    folds = [
        FoldResult(
            fold_id=k,
            model_name="m",
            y_train=y[tr],
            y_test=y[te],
            y_pred_train=np.zeros(tr.size),
            y_pred_test=np.zeros(te.size),
            train_idx=tr,
            test_idx=te,
        )
        for k, (tr, te) in enumerate(splitter.split(np.empty((n, 0)), y))
    ]
    return CVResult(model_name="m", task_type=TaskType.REGRESSION, folds=folds)


def _data(n_years: int = 9, per_year: int = 30, seed: int = 0):
    rng = np.random.default_rng(seed)
    days = [rng.integers(0, 365, per_year).astype("timedelta64[D]") for _ in range(n_years)]
    times = np.concatenate([np.datetime64(f"{2010 + i}-01-01") + d for i, d in enumerate(days)])
    coords = rng.uniform(0, 100, size=(times.size, 2))
    y = (rng.random(times.size) < 0.2).astype(int)
    return times, coords, y


class TestFoldSummary:
    def test_space_time_cells(self):
        times, coords, y = _data()
        spatial = SpatialBlockSplitter(coords, n_splits=3, n_blocks_per_fold=2)
        sp = SpaceTimeSplitter(spatial, YearGroupSplitter(times, 3))
        df = fold_summary(sp, _cv(sp, y.size, y), y, TaskType.CLASSIFICATION)

        assert len(df) == sp.get_n_splits()
        assert {"Spatial_fold", "Year_group", "Years", "Group_years", "Single_class"} <= set(df.columns)
        assert df[["Spatial_fold", "Year_group"]].drop_duplicates().shape[0] == len(df)
        assert df["Test_rows"].sum() == y.size  # every row tested once
        # The rarer class here is 1
        assert df["Test_rarer"].sum() == y.sum()
        years = season_years(times)
        for g, span in df.groupby("Year_group")["Group_years"].first().items():
            in_group = years[sp.years.group_id_ == g]
            assert span == f"{in_group.min()}-{in_group.max()}"

    def test_year_groups_have_no_spatial_fold(self):
        times, _, y = _data()
        sp = YearGroupSplitter(times, n_splits=3)
        df = fold_summary(sp, _cv(sp, y.size, y), y, TaskType.CLASSIFICATION)
        assert "Spatial_fold" not in df.columns and df["Year_group"].tolist() == [0, 1, 2]

    def test_random_folds_and_no_splitter_give_counts_only(self):
        _, _, y = _data()
        sp = StratifiedKFold(n_splits=4, shuffle=True, random_state=0)
        cv = _cv(sp, y.size, y)
        for splitter in (sp, None):
            df = fold_summary(splitter, cv, y, TaskType.CLASSIFICATION)
            assert list(df.columns) == [
                "Fold",
                "Test_rows",
                "Test_rarer",
                "Train_rows",
                "Train_rarer",
                "Single_class",
            ]

    def test_rarer_class_is_counted_even_when_it_is_zero(self):
        y = np.array([1] * 8 + [0] * 2)
        cv = _cv(StratifiedKFold(n_splits=2), y.size, y)
        df = fold_summary(None, cv, y, TaskType.CLASSIFICATION)
        assert df["Test_rarer"].tolist() == [1, 1] and not df["Single_class"].any()

    def test_single_class_fold_is_flagged(self):
        y = np.array([0, 0, 0, 0, 1, 1, 0, 1])
        a, b = np.arange(4), np.arange(4, 8)
        zeros = np.zeros(4)
        folds = [
            FoldResult(0, "m", y[b], y[a], zeros, zeros, train_idx=b, test_idx=a),
            FoldResult(1, "m", y[a], y[b], zeros, zeros, train_idx=a, test_idx=b),
        ]
        df = fold_summary(None, CVResult("m", TaskType.CLASSIFICATION, folds), y, TaskType.CLASSIFICATION)
        assert df["Single_class"].tolist() == [True, False]

    def test_regression_counts_non_zero_rows(self):
        y = np.array([0.0, 0, 2.5, 0, 1.0, 0])
        cv = _cv(StratifiedKFold(n_splits=2), y.size, (y > 0).astype(int))
        df = fold_summary(None, cv, y, TaskType.REGRESSION)
        assert df["Test_nonzero"].sum() == 2 and "Single_class" not in df.columns
        assert "Test_rarer" not in df.columns

    def test_fold_column_keeps_fold_ids_when_a_fold_failed(self):
        y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0])
        cv = _cv(StratifiedKFold(n_splits=3), y.size, y)
        cv.folds.pop(1)
        cv.failed_folds = [1]
        df = fold_summary(None, cv, y, TaskType.CLASSIFICATION)
        assert df["Fold"].tolist() == [0, 2]

    def test_regression_counts_non_zero_rows_even_when_they_are_the_majority(self):
        y = np.array([3.0, 1, 2.5, 0, 1.0, 4])
        cv = _cv(StratifiedKFold(n_splits=2), y.size, (y > 0).astype(int))
        df = fold_summary(None, cv, y, TaskType.REGRESSION)
        assert df["Test_nonzero"].sum() == 5
