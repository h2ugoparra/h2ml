"""
tests/core/test_calibrated_svc.py

CalibratedSVC replaces SVC(probability=True), which scikit-learn 1.11 removes (#131).
It takes SVC's own parameters, so search spaces, class_weight injection and
best_params keep working unchanged.
"""

from __future__ import annotations

import pickle
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from h2ml.core.base import TaskType
from h2ml.core.calibrated_svc import CalibratedSVC
from h2ml.features.shap_importance import _is_linear_svm, _uses_model_agnostic_explainer
from h2ml.utils.registry import CLASSIFIER_REGISTRY


@pytest.fixture(scope="module")
def binary():
    return make_classification(n_samples=120, n_features=4, random_state=0)


@pytest.fixture(scope="module")
def multiclass():
    return make_classification(n_samples=150, n_features=5, n_informative=3, n_classes=3, random_state=0)


class TestFitAndPredict:
    def test_fits_without_the_probability_deprecation(self, binary):
        X, y = binary
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            CalibratedSVC(random_state=0).fit(X, y)

    def test_predict_proba_is_a_distribution_over_classes(self, multiclass):
        X, y = multiclass
        model = CalibratedSVC(random_state=0).fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(y), 3)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        np.testing.assert_array_equal(model.classes_, [0, 1, 2])

    def test_predict_is_the_svc_decision_not_argmax_proba(self, binary):
        # SVC(probability=True).predict used the decision function; keep that.
        X, y = binary
        model = CalibratedSVC(random_state=0).fit(X, y)
        np.testing.assert_array_equal(model.predict(X), model.svc_.predict(X))

    def test_probabilities_track_the_labels(self, binary):
        X, y = binary
        proba = CalibratedSVC(random_state=0).fit(X, y).predict_proba(X)[:, 1]
        assert proba[y == 1].mean() > proba[y == 0].mean() + 0.3


class TestSvcParameters:
    def test_parameters_reach_the_inner_svc(self, binary):
        X, y = binary
        model = CalibratedSVC(C=0.3, kernel="linear", class_weight="balanced", max_iter=5000).fit(X, y)
        inner = model.calibrated_.calibrated_classifiers_[0].estimator
        assert (inner.C, inner.kernel, inner.class_weight, inner.max_iter) == (0.3, "linear", "balanced", 5000)
        assert inner is model.svc_

    def test_clone_and_set_params_use_svc_names(self):
        model = clone(CalibratedSVC(random_state=42)).set_params(C=2.0, gamma=0.1, class_weight="balanced")
        params = model.get_params()
        assert (params["C"], params["gamma"], params["class_weight"], params["random_state"]) == (
            2.0,
            0.1,
            "balanced",
            42,
        )

    def test_pickles(self, binary):
        X, y = binary
        model = CalibratedSVC(random_state=0).fit(X, y)
        loaded = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(loaded.predict_proba(X), model.predict_proba(X))


class TestRegistryAndShap:
    def test_registry_svc_is_calibrated_and_keeps_its_name(self):
        entry = CLASSIFIER_REGISTRY["SVC"]
        assert entry.model_cls is CalibratedSVC
        assert "probability" not in entry.default_kwargs
        assert entry.supports_class_weight

    def test_tuned_params_apply_on_top_of_registry_defaults(self):
        entry = CLASSIFIER_REGISTRY["SVC"]
        model = clone(entry.model_cls(**entry.default_kwargs)).set_params(C=0.5, kernel="linear")
        assert model.get_params()["max_iter"] == entry.default_kwargs["max_iter"]

    def test_shap_uses_the_model_agnostic_explainer_even_for_linear_kernels(self):
        # Calibrated output is a sigmoid of the decision function, not linear in X.
        model = CalibratedSVC(kernel="linear")
        assert not _is_linear_svm(model)
        assert _uses_model_agnostic_explainer(model, TaskType.CLASSIFICATION)
