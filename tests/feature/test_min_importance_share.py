"""
tests/feature/test_min_importance_share.py

Tests for the low-contribution filter: remove_low_importance_features(),
FeatureSelector(min_importance_share=...) and PipelineConfig.min_importance_share.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from h2ml.core.base import TaskType
from h2ml.core.feature_store import PipelineData
from h2ml.features.correlation import remove_low_importance_features
from h2ml.features.selector import FeatureSelector
from h2ml.pipeline.pipeline import PipelineConfig
from h2ml.pipeline.step import make_classifier, make_regressor

# shares: a 0.50, b 0.30, c 0.15, d 0.04, e 0.01
_IMPORTANCE = pd.Series([50.0, 30.0, 15.0, 4.0, 1.0], index=["a", "b", "c", "d", "e"])


class TestRemoveLowImportanceFeatures:
    def test_drops_below_share(self):
        assert remove_low_importance_features(list(_IMPORTANCE.index), _IMPORTANCE, 0.05) == ["a", "b", "c"]

    def test_share_at_threshold_is_kept(self):
        assert remove_low_importance_features(list(_IMPORTANCE.index), _IMPORTANCE, 0.04) == ["a", "b", "c", "d"]

    def test_shares_renormalised_over_candidates(self):
        # Over all five d has 4%; over [b, d] alone it has 4/34 ≈ 12%, so it survives.
        assert remove_low_importance_features(["b", "d"], _IMPORTANCE, 0.05) == ["b", "d"]

    def test_single_pass_no_cascade(self):
        # After dropping e (1%), d would be 4/99 ≈ 4.04% — still kept at 0.02: no re-cut.
        assert remove_low_importance_features(list(_IMPORTANCE.index), _IMPORTANCE, 0.02) == ["a", "b", "c", "d"]

    def test_all_zero_importance_keeps_all(self):
        zeros = pd.Series(0.0, index=["x", "y"])
        assert remove_low_importance_features(["x", "y"], zeros, 0.1) == ["x", "y"]

    @pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
    def test_invalid_share_raises(self, bad):
        with pytest.raises(ValueError, match="min_importance_share"):
            remove_low_importance_features(["a"], _IMPORTANCE, bad)


class TestSelectorMinImportanceShare:
    def _fit(self, share, min_features=1, corr_threshold=1.0):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 5))
        store = PipelineData(X=X, feature_names=list(_IMPORTANCE.index), y=(X[:, 0] > 0).astype(int))
        selector = FeatureSelector(
            make_classifier(RandomForestClassifier(n_estimators=5, random_state=0)),
            TaskType.CLASSIFICATION,
            corr_threshold=corr_threshold,
            min_features=min_features,
            min_importance_share=share,
        )
        with patch(
            "h2ml.features.selector.get_oof_shap_values",
            return_value=(np.zeros((100, 5)), _IMPORTANCE),
        ):
            selector.fit(store)
        return selector

    def test_off_by_default(self):
        assert self._fit(None).selected_features_ == ["a", "b", "c", "d", "e"]

    def test_drops_low_contribution_features(self):
        selector = self._fit(0.05)
        assert selector.selected_features_ == ["a", "b", "c"]
        assert selector.removed_features == ["d", "e"]

    def test_min_features_restores_top_ranked(self):
        assert self._fit(0.2, min_features=3).selected_features_ == ["a", "b", "c"]

    def test_applied_after_correlation_filter(self):
        # Make b a copy of a: the correlation filter drops b first, then shares are
        # renormalised over a, c, d, e (total 70) — d = 4/70 ≈ 5.7% survives a 5% cut.
        rng = np.random.default_rng(0)
        X = rng.standard_normal((100, 5))
        X[:, 1] = X[:, 0]
        store = PipelineData(X=X, feature_names=list(_IMPORTANCE.index), y=(X[:, 0] > 0).astype(int))
        selector = FeatureSelector(
            make_classifier(RandomForestClassifier(n_estimators=5, random_state=0)),
            TaskType.CLASSIFICATION,
            corr_threshold=0.7,
            min_importance_share=0.05,
        )
        with patch(
            "h2ml.features.selector.get_oof_shap_values",
            return_value=(np.zeros((100, 5)), _IMPORTANCE),
        ):
            selector.fit(store)
        assert selector.selected_features_ == ["a", "c", "d"]
        assert selector.removal_reasons_ == {"b": "correlated", "e": "low_importance"}

    def test_plot_legend_shows_each_removal_reason(self, monkeypatch):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from h2ml.plots.plots import shap_importance

        monkeypatch.setattr(plt, "show", lambda: None)
        selector = self._fit(0.05)
        selector.removal_reasons_["c"] = "correlated"  # simulate a correlation drop as well
        selector.selected_features_ = ["a", "b"]
        shap_importance(selector)
        labels = [t.get_text() for t in plt.gca().get_legend().get_texts()]
        plt.close("all")
        assert labels == ["Selected", "Removed (correlated)", "Removed (low contribution)"]

    def test_removal_reason_recorded(self):
        summary = self._fit(0.05).importance_summary().set_index("feature")
        assert summary.loc[["d", "e"], "removed_by"].tolist() == ["low_importance", "low_importance"]
        assert summary.loc[["a", "b", "c"], "removed_by"].isna().all()

    def test_restored_feature_has_no_removal_reason(self):
        selector = self._fit(0.2, min_features=3)
        assert "c" not in selector.removal_reasons_
        assert selector.removal_reasons_ == {"d": "low_importance", "e": "low_importance"}

    def test_old_selector_without_reasons_reports_removed(self):
        selector = self._fit(0.05)
        del selector.removal_reasons_  # as unpickled from before reasons were recorded
        removed_by = selector.importance_summary()["removed_by"]
        assert removed_by.isna().tolist() == [True, True, True, False, False]
        assert removed_by.iloc[3:].tolist() == ["removed", "removed"]

    def test_invalid_share_raises(self):
        with pytest.raises(ValueError, match="min_importance_share"):
            FeatureSelector(
                make_classifier(RandomForestClassifier()),
                TaskType.CLASSIFICATION,
                min_importance_share=1.0,
            )


class TestConfigMinImportanceShare:
    def test_default_none(self):
        assert PipelineConfig().min_importance_share is None

    def test_invalid_raises(self):
        with pytest.raises(ValueError, match="min_importance_share"):
            PipelineConfig(min_importance_share=0.0)

    def test_forwarded_to_selector(self):
        from h2ml.pipeline.pipeline import H2MLPipeline

        pipeline = H2MLPipeline(PipelineConfig(min_importance_share=0.02))
        rng = np.random.default_rng(0)
        store = PipelineData(X=rng.standard_normal((20, 2)), feature_names=["x", "y"], y=rng.integers(0, 2, 20))
        selector = pipeline._make_selector(pipeline.models[0].name, store, None)
        assert selector.min_importance_share == 0.02


class TestRegressionMinImportanceShare:
    """Unmocked end-to-end check on a regressor: real OOF TreeExplainer SHAP."""

    @staticmethod
    def _store() -> PipelineData:
        rng = np.random.default_rng(0)
        X = rng.standard_normal((300, 6))
        X[:, 1] = X[:, 0] + 0.05 * rng.standard_normal(300)  # near-copy of f0
        y = 3 * X[:, 0] + 1.5 * X[:, 2] + rng.standard_normal(300)  # f3, f4, f5 are noise
        return PipelineData(X=X, feature_names=[f"f{i}" for i in range(6)], y=y)

    def test_drops_correlated_and_low_contribution_features(self):
        selector = FeatureSelector(
            make_regressor(RandomForestRegressor(n_estimators=50, random_state=0)),
            TaskType.REGRESSION,
            min_importance_share=0.05,
        ).fit(self._store())
        assert set(selector.selected_features_) == {"f0", "f2"}
        assert selector.removal_reasons_ == {
            "f1": "correlated",
            "f3": "low_importance",
            "f4": "low_importance",
            "f5": "low_importance",
        }

    def test_forwarded_to_selector(self):
        from h2ml.pipeline.pipeline import H2MLPipeline

        pipeline = H2MLPipeline(PipelineConfig(task_type="regression", metric="R2", min_importance_share=0.05))
        selector = pipeline._make_selector(pipeline.models[0].name, self._store(), None)
        assert selector.task_type == TaskType.REGRESSION
        assert selector.min_importance_share == 0.05
