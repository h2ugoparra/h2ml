"""
SVC with probabilities, without SVC(probability=True).

scikit-learn 1.9 deprecated SVC(probability=True) and 1.11 removes it, pointing to
CalibratedClassifierCV(SVC(), ensemble=False). That wrapper renames every SVC parameter
(C becomes estimator__C), which would leak into search spaces, class_weight injection and
saved best_params. CalibratedSVC takes SVC's own parameters and builds the wrapper at fit
time, so nothing outside it changes.
"""

from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


class CalibratedSVC(ClassifierMixin, BaseEstimator):
    """
    SVC whose predict_proba is Platt-scaled on internal 5-fold CV, as SVC(probability=True) was.

    With ensemble=False the CV folds only fit the sigmoid; the SVC itself is refitted on all
    rows (``svc_``), so ``predict`` is that SVC's decision, the same as SVC(probability=True).
    Multiclass probabilities are one-vs-rest sigmoids, normalised, rather than libsvm's pairwise
    coupling, so they differ slightly from the old ones.

    Parameters are SVC's (see sklearn.svm.SVC), minus ``probability``.
    """

    def __init__(
        self,
        *,
        C=1.0,
        kernel="rbf",
        degree=3,
        gamma="scale",
        coef0=0.0,
        shrinking=True,
        tol=1e-3,
        cache_size=200,
        class_weight=None,
        verbose=False,
        max_iter=-1,
        decision_function_shape="ovr",
        break_ties=False,
        random_state=None,
    ):
        self.C = C
        self.kernel = kernel
        self.degree = degree
        self.gamma = gamma
        self.coef0 = coef0
        self.shrinking = shrinking
        self.tol = tol
        self.cache_size = cache_size
        self.class_weight = class_weight
        self.verbose = verbose
        self.max_iter = max_iter
        self.decision_function_shape = decision_function_shape
        self.break_ties = break_ties
        self.random_state = random_state

    def fit(self, X, y):
        svc = SVC(**self.get_params())
        self.calibrated_ = CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False).fit(X, y)
        self.svc_ = self.calibrated_.calibrated_classifiers_[0].estimator
        self.classes_ = self.calibrated_.classes_
        self.n_features_in_ = self.calibrated_.n_features_in_
        return self

    def predict(self, X):
        return self.svc_.predict(X)

    def predict_proba(self, X):
        return self.calibrated_.predict_proba(X)

    def decision_function(self, X):
        return self.svc_.decision_function(X)
