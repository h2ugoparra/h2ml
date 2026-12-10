"""
tests/pipeline/test_year_cv_pipeline.py

Pipeline wiring of cv_groups="year" and space_time: config validation, the splitter
steps 1/3/4 share, fold counts under space_time, the whole-year holdout, the
Nadeau–Bengio ratio and persistence. Step 2 (SHAP) is mocked as in test_holdout.py.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from h2ml.core.feature_store import PipelineData
from h2ml.core.spatial_config import SpatialCVConfig
from h2ml.evaluation.ranking import fold_size_ratio
from h2ml.features.selector import FeatureSelector
from h2ml.features.spatial_cv import SpaceTimeSplitter, YearGroupSplitter, season_years
from h2ml.persistence.result_io import load_result, save_result
from h2ml.pipeline.holdout import split_holdout
from h2ml.pipeline.pipeline import H2MLPipeline, PipelineConfig
from h2ml.pipeline.step import make_regressor

FEATURE_NAMES = [f"feat_{i}" for i in range(4)]
YEARS = range(2010, 2019)  # 9 years
PER_YEAR = 30


def _store(with_coords: bool = True, seed: int = 0) -> PipelineData:
    rng = np.random.default_rng(seed)
    n = len(YEARS) * PER_YEAR
    times = np.concatenate(
        [np.datetime64(f"{yr}-01-01") + rng.integers(0, 365, PER_YEAR).astype("timedelta64[D]") for yr in YEARS]
    )
    X = rng.standard_normal((n, len(FEATURE_NAMES)))
    y = X[:, 0] + 0.3 * rng.standard_normal(n)
    coords = rng.uniform(0, 100, size=(n, 2)) if with_coords else None
    return PipelineData(X=X, feature_names=FEATURE_NAMES, y=y, coords=coords, times=times)


def _mock_selector():
    selected = FEATURE_NAMES[:2]
    sel = MagicMock(spec=FeatureSelector)
    sel.selected_features_ = selected
    sel.fit_transform.side_effect = lambda store, y=None: store.select(selected)
    sel.transform.side_effect = lambda store: store.select(selected)
    return patch("h2ml.pipeline.pipeline.FeatureSelector", return_value=sel)


def _pipeline(model=None, **kwargs) -> H2MLPipeline:
    config = PipelineConfig(
        task_type="regression", metric="R2", n_splits=3, n_trials=1, spatial_cv_method="block", **kwargs
    )
    return H2MLPipeline(config=config, models=[model or make_regressor(Ridge(), name="Ridge")])


class TestConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"cv_groups": "month"},
            {"year_start_month": 0},
            {"year_start_month": 13},
            {"year_gap": -1},
            {"year_gap": 1.5},
            {"year_gap": True},
            {"space_time": True},
        ],
    )
    def test_invalid(self, kwargs):
        with pytest.raises(ValueError):
            PipelineConfig(**kwargs)

    def test_forwarded_to_spatial_cv(self):
        cfg = PipelineConfig(cv_groups="year", year_start_month=7, year_gap=1, space_time=True)
        assert cfg.spatial_cv == SpatialCVConfig(
            spatial_cv_method="spcv", cv_groups="year", year_start_month=7, year_gap=1, space_time=True
        )

    def test_requires_times(self):
        store = _store()
        store = PipelineData(X=store.X, feature_names=FEATURE_NAMES, y=store.y, coords=store.coords)
        with pytest.raises(ValueError, match="requires store.times"):
            _pipeline(cv_groups="year").run_step1_only(store)

    def test_space_time_requires_coords(self):
        with pytest.raises(ValueError, match="requires store.coords"):
            _pipeline(cv_groups="year", space_time=True).run_step1_only(_store(with_coords=False))


class TestYearCV:
    def test_steps_hold_out_whole_years(self):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year").run_step1_to_step3(store)
        assert result.cv_type == "year"
        assert isinstance(result.splitter, YearGroupSplitter)
        years = season_years(store.times)
        for cv in (result.step1_cv_result[0], result.best_cv_result):
            assert len(cv.folds) == 3
            for f in cv.folds:
                assert set(years[f.train_idx]).isdisjoint(years[f.test_idx])

    def test_year_gap_reaches_cv(self):
        with _mock_selector():
            result = _pipeline(cv_groups="year", year_gap=1).run_step1_only(_store())
        years = season_years(_store().times)
        for f in result.step1_cv_result[0].folds:
            lo, hi = years[f.test_idx].min(), years[f.test_idx].max()
            assert not ((years[f.train_idx] >= lo - 1) & (years[f.train_idx] <= hi + 1)).any()

    def test_step4_optimizer_gets_the_year_splitter(self):
        captured = {}

        def fake_run_study(**kwargs):
            captured["splitter"] = kwargs["_splitter"]
            study = MagicMock()
            study.best_params = {"n_estimators": 10, "max_depth": 3}
            return study

        model = make_regressor(RandomForestRegressor(n_estimators=10, random_state=0))
        pipeline = _pipeline(model=model, cv_groups="year", year_gap=1)
        with _mock_selector(), patch("h2ml.pipeline.pipeline.run_study", side_effect=fake_run_study):
            result = pipeline.run(_store(with_coords=False))
        assert captured["splitter"] is result.splitter
        assert isinstance(result.splitter, YearGroupSplitter)

    def test_auto_holdout_is_latest_whole_years(self):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year", holdout_frac=0.2).run(store)
        years = season_years(store.times)
        assert result.holdout_strategy == "time"
        assert set(years[result.holdout_idx]) == {2017, 2018}
        assert np.sum(np.isin(years, [2017, 2018])) == result.holdout_idx.size

    def test_time_holdout_without_cv_groups_is_unchanged(self):
        store = _store()
        dev, test, strategy = split_holdout(store, "regression", 0.1, "time", 0, spatial=SpatialCVConfig())
        assert strategy == "time" and test.size == int(np.ceil(0.1 * store.n_samples))


class TestSpaceTimeCV:
    def test_folds_and_fold_count(self):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year", space_time=True).run_step1_to_step3(store)
        assert result.cv_type == "space_time"
        assert isinstance(result.splitter, SpaceTimeSplitter)
        n_folds = result.splitter.get_n_splits()
        assert n_folds == 9
        assert len(result.best_cv_result.folds) == n_folds
        assert result.step1_fold_df["Fold"].nunique() == n_folds

    def test_ratio_is_measured_and_below_kfold_default(self):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year", space_time=True).run_step1_only(store)
        ratio = result.test_train_ratio()
        assert ratio == pytest.approx(fold_size_ratio(result.splitter, store.n_samples))
        # Test ≈ 1/9 of rows, train ≈ 4/9: about 1/4, not the 1/(9-1) a 9-fold k-fold would assume.
        assert 0.15 < ratio < 0.4
        robust = result.ranking_robustness(step=1)
        assert "Gap_SE" in robust.columns

    def test_spatial_runs_keep_kfold_ratio(self):
        with _mock_selector():
            result = _pipeline().run_step1_only(_store())
        assert result.cv_type == "spatial" and result.test_train_ratio() is None

    def test_save_load_keeps_design(self, tmp_path):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year", space_time=True).run_step1_to_step3(store)
        result.selector = None  # the mocked selector cannot be pickled
        save_result(result, tmp_path / "r")
        loaded = load_result(tmp_path / "r")
        assert loaded.cv_type == "space_time"
        assert isinstance(loaded.splitter, SpaceTimeSplitter)
        assert loaded.splitter.get_n_splits() == result.splitter.get_n_splits()

    def test_fold_summary_and_cell_plot(self, tmp_path):
        import matplotlib

        matplotlib.use("Agg")
        from h2ml.plots import plot_space_time_cells

        with _mock_selector():
            result = _pipeline(cv_groups="year", space_time=True).run_step1_only(_store())
        df = result.fold_summary()
        assert len(df) == result.splitter.get_n_splits() == 9
        assert df["Test_rows"].sum() == result.features.n_samples
        assert sorted(df["Group_years"].unique()) == ["2010-2012", "2013-2015", "2016-2018"]
        out = tmp_path / "cells.png"
        plot_space_time_cells(df, save_path=out)
        assert out.exists() and out.stat().st_size > 0
        with pytest.raises(ValueError, match="space-time"):
            plot_space_time_cells(df.drop(columns="Spatial_fold"))
        with pytest.raises(ValueError, match="Test_rarer or Test_nonzero"):
            plot_space_time_cells(df.drop(columns="Test_nonzero"))  # regression run

    @pytest.mark.parametrize(("col", "label"), [("rarer", "Test rarer-class rows"), ("nonzero", "Test non-zero rows")])
    def test_cell_plot_labels_follow_the_counted_rows(self, monkeypatch, col, label):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from h2ml.plots import plot_space_time_cells

        monkeypatch.setattr(plt, "show", lambda: None)
        df = pd.DataFrame(
            {
                "Fold": [0, 1],
                "Spatial_fold": [0, 1],
                "Year_group": [0, 0],
                "Group_years": ["2010-2012"] * 2,
                "Test_rows": [10, 12],
                f"Test_{col}": [3, 4],
                "Train_rows": [12, 10],
                f"Train_{col}": [4, 3],
            }
        )
        plot_space_time_cells(df)
        fig = plt.gcf()
        assert fig.axes[-1].get_ylabel() == label  # colour bar
        assert label.removeprefix("Test ") in fig.axes[0].get_title()
        plt.close("all")

    def test_final_model_builds_with_local_conformal_and_aoa(self):
        store = _store()
        with _mock_selector():
            result = _pipeline(cv_groups="year", space_time=True).run_step1_to_step3(store)
        model = result.build_final_model()
        assert model.local_conformal is not None
        assert model.applicability is not None
