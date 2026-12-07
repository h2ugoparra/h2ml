"""
tests/evaluation/test_skill.py

oof_skill: pooled out-of-fold Brier and its skill over per-fold and overall prevalence.
"""

from __future__ import annotations

import numpy as np
import pytest

from h2ml.core.base import TaskType
from h2ml.core.cv_result import CVResult, FoldResult
from h2ml.evaluation.skill import oof_skill


def _cv(y: np.ndarray, probs: np.ndarray, test_folds: list[np.ndarray], prob_matrix: bool = False) -> CVResult:
    """CVResult whose fold k tests test_folds[k] and trains on every other row."""
    folds = []
    for k, te in enumerate(test_folds):
        tr = np.setdiff1d(np.arange(y.size), te)
        p = probs[te]
        folds.append(
            FoldResult(
                fold_id=k,
                model_name="m",
                y_train=y[tr],
                y_test=y[te],
                y_pred_train=np.zeros(tr.size),
                y_pred_test=(p > 0.5).astype(int),
                y_prob_test=np.column_stack([1 - p, p]) if prob_matrix else p,
                train_idx=tr,
                test_idx=te,
            )
        )
    return CVResult(model_name="m", task_type=TaskType.CLASSIFICATION, folds=folds)


Y = np.array([0, 0, 0, 1, 0, 0, 1, 1, 0, 1])
FOLDS = [np.arange(0, 5), np.arange(5, 10)]


class TestOofSkill:
    def test_perfect_model_scores_one(self):
        s = oof_skill(_cv(Y, Y.astype(float), FOLDS), Y)
        assert s == {"OOF_Brier": 0.0, "OOF_BSS": 1.0, "OOF_BSS_overall": 1.0}

    def test_overall_prevalence_scores_zero_on_overall_reference(self):
        s = oof_skill(_cv(Y, np.full(Y.size, Y.mean()), FOLDS), Y)
        assert s["OOF_BSS_overall"] == pytest.approx(0.0)
        assert s["OOF_Brier"] == pytest.approx(Y.mean() * (1 - Y.mean()))

    def test_training_prevalence_scores_zero_on_fold_reference(self):
        # Each fold predicts its own training prevalence: exactly the per-fold reference
        probs = np.empty(Y.size)
        for te in FOLDS:
            probs[te] = Y[np.setdiff1d(np.arange(Y.size), te)].mean()
        s = oof_skill(_cv(Y, probs, FOLDS), Y)
        assert s["OOF_BSS"] == pytest.approx(0.0)
        # Folds differ in prevalence (1/5 vs 3/5), so that reference does worse than the overall one
        assert s["OOF_BSS_overall"] < 0

    def test_worse_than_prevalence_is_negative(self):
        s = oof_skill(_cv(Y, 1 - Y.astype(float), FOLDS), Y)
        assert s["OOF_BSS"] < 0 and s["OOF_BSS_overall"] < 0

    def test_string_labels_use_second_sorted_class(self):
        labels = np.where(Y == 1, "yes", "no")
        numeric = oof_skill(_cv(Y, np.full(Y.size, 0.3), FOLDS), Y)
        assert oof_skill(_cv(labels, np.full(Y.size, 0.3), FOLDS), labels) == pytest.approx(numeric)

    def test_rows_outside_any_fold_are_ignored(self):
        partial = oof_skill(_cv(Y, Y.astype(float), FOLDS[:1]), Y)
        assert partial is not None and partial["OOF_Brier"] == 0.0

    def test_regression_and_multiclass_return_none(self):
        reg = CVResult(model_name="m", task_type=TaskType.REGRESSION, folds=[])
        assert oof_skill(reg, Y) is None
        y3 = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        assert oof_skill(_cv(y3, np.full(10, 0.5), FOLDS), y3) is None
        assert oof_skill(_cv(Y, np.full(10, 0.5), FOLDS, prob_matrix=True), Y) is None
