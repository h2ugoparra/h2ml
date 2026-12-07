"""
tests/pipeline/test_skill_warning.py

PipelineResult.oof_skill and the [skill] warning for classifiers whose out-of-fold
probabilities do no better than each fold's training prevalence.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from h2ml.core.feature_store import PipelineData
from h2ml.features.selector import FeatureSelector
from h2ml.pipeline.pipeline import H2MLPipeline, PipelineConfig
from h2ml.pipeline.step import make_classifier, make_regressor

FEATURE_NAMES = [f"feat_{i}" for i in range(4)]


def _store(informative: bool, n: int = 300, seed: int = 0) -> PipelineData:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, len(FEATURE_NAMES)))
    y = (X[:, 0] + 0.3 * rng.standard_normal(n) > 0.8) if informative else rng.random(n) < 0.2
    return PipelineData(X=X, feature_names=FEATURE_NAMES, y=y.astype(int))


def _mock_selector():
    sel = MagicMock(spec=FeatureSelector)
    sel.selected_features_ = FEATURE_NAMES[:2]
    sel.fit_transform.side_effect = lambda store, y=None: store.select(FEATURE_NAMES[:2])
    sel.transform.side_effect = lambda store: store.select(FEATURE_NAMES[:2])
    return patch("h2ml.pipeline.pipeline.FeatureSelector", return_value=sel)


def _run(model, store, task_type="classification", metric="Brier"):
    config = PipelineConfig(task_type=task_type, metric=metric, n_splits=3, n_jobs=1, verbose=False)
    with _mock_selector():
        return H2MLPipeline(config=config, models=[model]).run_step1_to_step3(store)


def _skill_warnings(result) -> list[str]:
    return [w for w in result.cv_warnings if w.startswith("[skill]")]


class TestSkillWarning:
    def test_prevalence_only_model_is_flagged(self):
        # A "prior" dummy predicts each fold's training prevalence: exactly the reference, BSS = 0
        result = _run(make_classifier(DummyClassifier(strategy="prior"), name="Prior"), _store(informative=False))
        assert result.oof_skill()["OOF_BSS"] == pytest.approx(0.0, abs=1e-12)
        (warning,) = _skill_warnings(result)
        assert "no skill" in warning and "Prior" in warning

    def test_informative_model_is_not_flagged(self):
        result = _run(make_classifier(LogisticRegression(max_iter=500), name="LR"), _store(informative=True))
        assert result.oof_skill()["OOF_BSS"] > 0.3
        assert not _skill_warnings(result)

    def test_regression_has_no_skill_check(self):
        store = _store(informative=True)
        store = PipelineData(X=store.X, feature_names=FEATURE_NAMES, y=store.X[:, 0])
        result = _run(make_regressor(Ridge(), name="Ridge"), store, task_type="regression", metric="R2")
        assert result.oof_skill() is None and not _skill_warnings(result)

    def test_fold_summary_of_random_cv(self):
        result = _run(make_classifier(LogisticRegression(max_iter=500), name="LR"), _store(informative=True))
        df = result.fold_summary()
        assert len(df) == 3 and df["Test_rows"].sum() == result.features.n_samples
        assert not df["Single_class"].any()
