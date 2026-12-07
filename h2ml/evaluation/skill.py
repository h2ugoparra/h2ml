"""
h2ml/evaluation/skill.py

Skill of a binary classifier's out-of-fold probabilities over prevalence-only references.

The Brier score depends on prevalence: a constant prediction at prevalence p scores
p(1 − p), 0.032 at 3 % but 0.21 at 30 %. So a raw Brier cannot say whether a model has
learned anything, nor be compared across targets. The Brier skill score
BSS = 1 − Brier / Brier_reference can: 1 is perfect, 0 no better than the reference,
below 0 worse.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from h2ml.core.cv_result import CVResult


def oof_skill(cv_result: CVResult, y: np.ndarray) -> Optional[dict[str, float]]:
    """
    Pooled out-of-fold Brier score of a binary classifier and its skill over two references.

    Keys:
        OOF_Brier:        Brier score over all out-of-fold rows (one pooled number, unlike
                          the fold mean, which small or single-class folds can swing).
        OOF_BSS:          skill over each fold's training prevalence predicted on its test
                          rows — the no-feature model under the same CV. Use it to judge
                          whether a model has any skill (≤ 0: none) and to compare targets
                          or metrics.
        OOF_BSS_overall:  skill over the prevalence of all out-of-fold rows. Independent of
                          the fold layout, so use it to compare CV designs on one target:
                          per-fold references score worse when folds differ in prevalence
                          (spatial, space-time), which makes OOF_BSS slightly flattering there.

    Probabilities are for the second sorted class, as in CVResult. Class weighting inflates
    a model's probabilities on purpose, so weighted models often score below 0 here while
    still ranking rows well (AUC): read the BSS as a check of the probabilities themselves.

    Args:
        cv_result: CVResult of the model (e.g. PipelineResult.best_cv_result).
        y:         Targets of the rows the CV ran on (the fold indices point into it).

    Returns:
        The three scores, or None for regression, multiclass or a single-class target.
        A BSS is NaN when its reference has zero error.
    """
    if not cv_result.folds or cv_result.folds[0].y_prob_test is None:  # regression or no folds
        return None
    oof = cv_result.oof_predictions
    if oof is None or oof.ndim != 1:  # multiclass: a probability matrix
        return None
    y = np.asarray(y)
    classes = np.unique(y)
    if classes.size != 2:
        return None
    positive = (y == classes[1]).astype(float)

    reference = np.full(oof.size, np.nan)
    covered = np.zeros(oof.size, dtype=bool)
    for f in cv_result.folds:
        reference[f.test_idx] = positive[f.train_idx].mean()
        covered[f.test_idx] = True
    valid = covered & np.isfinite(oof)
    p, obs, ref = oof[valid], positive[: oof.size][valid], reference[valid]

    brier = float(np.mean((p - obs) ** 2))
    ref_fold = float(np.mean((ref - obs) ** 2))
    ref_overall = float(np.mean((obs.mean() - obs) ** 2))
    return {
        "OOF_Brier": brier,
        "OOF_BSS": 1 - brier / ref_fold if ref_fold > 0 else float("nan"),
        "OOF_BSS_overall": 1 - brier / ref_overall if ref_overall > 0 else float("nan"),
    }
