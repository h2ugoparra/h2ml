"""
h2ml/features/selector.py

FeatureSelector — pipeline step that orchestrates SHAP importance ranking
and correlation-based feature removal.

Plugs into the pipeline between step 2 (best model selection) and
step 4 (CV on reduced features):

    store_reduced = FeatureSelector(best_step, task_type).fit_transform(store, y)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from loguru import logger

from h2ml.core.base import BasePreprocessor, TaskType
from h2ml.core.feature_store import PipelineData
from h2ml.features.correlation import (
    remove_correlated_features,
    remove_high_vif_features,
    remove_low_importance_features,
)
from h2ml.features.shap_importance import get_oof_shap_values, get_shap_values


class FeatureSelector(BasePreprocessor):
    """
    Pipeline step that reduces features using SHAP importance + correlation filtering.

    Fit phase:
        1. Computes out-of-fold (OOF) SHAP values — each sample's importance is derived
           from the fold where it was held out, so no training sample leaks into its own
           SHAP computation. Set `use_oof=False` to revert to full-dataset SHAP.
        2. Ranks features by mean absolute SHAP importance.
        3. Removes features correlated above `corr_threshold` with higher-ranked features.
        4. Optionally (`max_vif`) removes multicollinear features, lowest-ranked first.
        5. Optionally (`min_importance_share`) removes features whose share of the
           retained features' total importance is below the threshold.
        6. Restores top-ranked features if fewer than `min_features` remain.
        7. Stores `selected_features_` for use in `transform`.

    Transform phase:
        Returns a reduced `PipelineData` containing only the selected features.

    Args:
        step:           A ModelWrapper whose class and params seed each fold's model.
                        The selector handles fitting internally.
        task_type:      TaskType.CLASSIFICATION or TaskType.REGRESSION.
        corr_threshold: Correlation threshold for feature removal (default 0.7).
        min_features:   Minimum number of features to retain. If correlation filtering
                        would drop below this, the top SHAP-ranked removed features are
                        restored until the minimum is met (default 1 — no guard).
        use_oof:        If True (default), compute SHAP via out-of-fold CV to avoid
                        information leakage into feature selection. If False, fit on
                        the full training set (faster, mildly optimistic step 3 scores).
        n_splits:       Folds for the OOF CV pass (used only when use_oof=True).
        random_state:   Seed for OOF fold shuffle and the PermutationExplainer.
        shap_save_path: Optional path to save SHAP array as .npy.
        max_background: Max background samples for the model-agnostic explainer (affects
                        non-tree, non-linear models such as SVC/SVR with rbf kernel). Larger
                        training folds are summarised with shap.kmeans to this size.
                        Default 100 — increase for more accurate SHAP at cost of speed.
        verbose:        Log selected/removed feature counts.
        train_target_fn: Step fitted on and applied to the targets each SHAP model is
                        trained on (e.g. winsorize clipping) — per training fold in OOF
                        mode, so its statistics never see held-out rows.
        n_jobs:         Worker processes for the model-agnostic explainer (row chunks are
                        explained in parallel; results do not depend on n_jobs). Default 1.
        max_vif:        When set, after the correlation filter drop the lowest-ranked
                        feature with a variance inflation factor above this value until
                        none is — catches features that are linear combinations of
                        several retained ones. None (default) skips the check.
        min_importance_share: When set, after the correlation and VIF filters drop
                        features whose mean |SHAP| is below this share of the total over
                        the retained features (e.g. 0.01 = 1%). Shares are relative, so
                        the cut does not depend on the SHAP output scale. Must be in
                        (0, 1); `min_features` still applies. None (default) skips it.
        keep_all:       Skip SHAP and keep every feature, for a model whose predictions
                        don't vary: it gives no ranking, so any reduction would follow
                        column order. feature_importance_ is then all zeros and
                        shap_values_ stays empty. Default False.
        _splitter:      Internal — a pre-built spatial splitter reused for the OOF
                        SHAP pass so it matches the pipeline's CV folds. Leave None
                        for non-spatial use; the pipeline injects it when relevant.

    Examples:
        >>> selector = FeatureSelector(best_step, TaskType.CLASSIFICATION, corr_threshold=0.7)
        >>> store_reduced = selector.fit_transform(store, store.y)
        >>> store_reduced.feature_names   # reduced feature list
    """

    def __init__(
        self,
        step: Any,
        task_type: TaskType,
        corr_threshold: float = 0.7,
        min_features: int = 1,
        use_oof: bool = True,
        n_splits: int = 5,
        random_state: int = 42,
        shap_save_path: Optional[Path] = None,
        max_background: int = 100,
        verbose: bool = False,
        train_target_fn: Optional[Callable] = None,
        n_jobs: int = 1,
        max_vif: Optional[float] = None,
        min_importance_share: Optional[float] = None,
        keep_all: bool = False,
        _splitter: Any = None,
    ):
        if min_features < 1:
            raise ValueError(f"min_features must be >= 1, got {min_features}")
        if max_vif is not None and max_vif <= 1:
            raise ValueError(f"max_vif must be > 1, got {max_vif}")
        if min_importance_share is not None and not 0 < min_importance_share < 1:
            raise ValueError(f"min_importance_share must be in (0, 1), got {min_importance_share}")
        super().__init__(name="FeatureSelector", verbose=verbose)
        self.step = step
        self.task_type = task_type
        self.corr_threshold = corr_threshold
        self.min_features = min_features
        self.use_oof = use_oof
        self.n_splits = n_splits
        self.random_state = random_state
        self.shap_save_path = shap_save_path
        self.max_background = max_background
        self.train_target_fn = train_target_fn
        self.n_jobs = n_jobs
        self.max_vif = max_vif
        self.min_importance_share = min_importance_share
        self.keep_all = keep_all
        self._splitter = _splitter

        # Set after fit
        self.selected_features_: list[str] = []
        self.removal_reasons_: dict[str, str] = {}
        self.feature_importance_: pd.Series = pd.Series(dtype=float)
        self.shap_values_: np.ndarray = np.array([])

    # ------------------------------------------------------------------
    # BasePreprocessor interface
    # ------------------------------------------------------------------

    def fit(
        self,
        store: PipelineData,
        y: Optional[np.ndarray] = None,
    ) -> "FeatureSelector":
        """
        Compute SHAP importance and determine selected features.

        Args:
            store: PipelineData containing the training data.
            y:     Unused — kept for API compatibility with BasePreprocessor.

        Returns:
            self, with shap_values_, feature_importance_ and selected_features_ set.
        """
        if self.keep_all:
            self.feature_importance_ = pd.Series(0.0, index=store.feature_names)
            self.selected_features_ = list(store.feature_names)
            self.removal_reasons_ = {}
            self._fitted = True
            return self

        if self.use_oof:
            self.shap_values_, self.feature_importance_ = get_oof_shap_values(
                step=self.step,
                store=store,
                task_type=self.task_type,
                n_splits=self.n_splits,
                random_state=self.random_state,
                save_path=self.shap_save_path,
                max_background=self.max_background,
                train_target_fn=self.train_target_fn,
                n_jobs=self.n_jobs,
                _splitter=self._splitter,
            )
        else:
            # Full-dataset SHAP: fit once on all training data, then explain.
            # Slightly faster but introduces mild optimistic bias in step 3 scores
            # because the feature subset is chosen with knowledge of all samples.
            from sklearn.base import clone
            from sklearn.preprocessing import StandardScaler

            X_train = store.X
            if getattr(self.step, "requires_scaling", False):
                X_train = StandardScaler().fit_transform(X_train)
            y_train = store.y if self.train_target_fn is None else self.train_target_fn(store.y)
            model = clone(self.step.estimator)
            model.fit(X_train, y_train)
            self.shap_values_, self.feature_importance_ = get_shap_values(
                model=model,
                store=store,
                task_type=self.task_type,
                save_path=self.shap_save_path,
                max_background=self.max_background,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )

        # Remove correlated features in importance order, recording which filter drops each
        self.removal_reasons_ = {}

        def _apply(kept: list[str], reason: str) -> None:
            kept_set = set(kept)
            for f in self.selected_features_:
                if f not in kept_set:
                    self.removal_reasons_[f] = reason
            self.selected_features_ = kept

        self.selected_features_ = list(self.feature_importance_.index)
        _apply(
            remove_correlated_features(
                X=store.to_frame(),
                feature_importance=self.feature_importance_,
                corr_threshold=self.corr_threshold,
            ),
            "correlated",
        )
        if self.max_vif is not None:
            _apply(remove_high_vif_features(store.to_frame(), self.selected_features_, max_vif=self.max_vif), "vif")
        if self.min_importance_share is not None:
            _apply(
                remove_low_importance_features(
                    self.selected_features_, self.feature_importance_, min_share=self.min_importance_share
                ),
                "low_importance",
            )

        # Enforce minimum — restore top SHAP-ranked features when threshold is too aggressive
        if len(self.selected_features_) < self.min_features:
            selected_set = set(self.selected_features_)
            restored = []
            for feature in self.feature_importance_.index:
                if feature not in selected_set:
                    restored.append(feature)
                    selected_set.add(feature)
                    if len(selected_set) >= self.min_features:
                        break
            self.selected_features_ = [f for f in self.feature_importance_.index if f in selected_set]
            for f in restored:
                self.removal_reasons_.pop(f, None)
            logger.warning(
                f"FeatureSelector: step-2 filters reduced features to "
                f"{len(self.selected_features_) - len(restored)} — below min_features={self.min_features}. "
                f"Restored {len(restored)} top-SHAP feature(s): {restored}."
            )

        self._fitted = True

        return self

    def transform(self, store: PipelineData) -> PipelineData:
        """
        Return a new PipelineData with only the selected features.

        Args:
            store: PipelineData to reduce (can be train or test set).

        Returns:
            Reduced PipelineData preserving feature names and y.
        """
        self._check_fitted()
        return store.select(self.selected_features_)

    def fit_transform(
        self,
        store: PipelineData,
        y: Optional[np.ndarray] = None,
    ) -> PipelineData:
        """
        Fit and transform in one call.

        Args:
            store: PipelineData to fit the selector on and then reduce.
            y:     Unused — kept for API compatibility with BasePreprocessor.

        Returns:
            Reduced PipelineData containing only the selected features.
        """
        return self.fit(store, y).transform(store)

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    @property
    def n_selected(self) -> int:
        """Number of features retained after the correlation filter."""
        return len(self.selected_features_)

    @property
    def removed_features(self) -> list[str]:
        """Features that were dropped during fit."""
        self._check_fitted()
        return [f for f in self.feature_importance_.index if f not in self.selected_features_]

    def importance_summary(self) -> pd.DataFrame:
        """
        Returns a DataFrame of all features with their SHAP importance, whether they
        were selected, and which step-2 filter removed them (`removed_by`):
        "correlated", "vif" or "low_importance"; missing for selected features. Selectors
        fitted before reasons were recorded report "removed".
        """
        self._check_fitted()
        reasons = getattr(self, "removal_reasons_", {})  # absent on older pickled selectors
        selected = set(self.selected_features_)
        features = self.feature_importance_.index
        return pd.DataFrame(
            {
                "feature": features,
                "importance": self.feature_importance_.values,
                "selected": [f in selected for f in features],
                "removed_by": [None if f in selected else reasons.get(f, "removed") for f in features],
            }
        ).reset_index(drop=True)

    def __repr__(self) -> str:
        fitted_info = f"selected={self.n_selected}" if self._fitted else "not fitted"
        shap_mode = "oof" if self.use_oof else "full"
        return (
            f"FeatureSelector("
            f"task_type={self.task_type.value!r}, "
            f"corr_threshold={self.corr_threshold}, "
            f"min_features={self.min_features}, "
            f"shap={shap_mode}, "
            f"{fitted_info})"
        )
