"""
h2ml/pipeline/final_model.py

FinalModel — deployment artifact produced after a full pipeline run.

Responsibilities
----------------
- Fit the best model (with best_params) on the full training dataset
- Handle per-sample scaling when the model requires it
- Expose predict() / predict_proba() for inference on new data
- Save / load via joblib

Separation of concerns
-----------------------
PipelineResult  — evaluation artifact (CV metrics, SHAP, stage selection)
FinalModel      — deployment artifact (fitted estimator ready for prediction)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from h2ml.pipeline.pipeline import PipelineResult

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from h2ml.core.base import TaskType
from h2ml.core.feature_store import PipelineData
from h2ml.evaluation.applicability import ApplicabilityDomain, build_applicability_domain

# Calibration types live in evaluation/conformal.py. They are imported here both for use
# by the factory helpers below and so that joblib pickles written before the move — which
# reference h2ml.pipeline.final_model.ConformalCalibration — still resolve on load.
from h2ml.evaluation.conformal import (
    ConformalCalibration,
    LocalConformalCalibration,
    _build_context,
    _time_bin,
)
from h2ml.persistence.versions import check_versions, read_versions, write_versions
from h2ml.pipeline.holdout import concat_stores, stage_store
from h2ml.preprocessing.transforms import (
    INVERSE_TRANSFORMS,
    MEAN_CORRECTABLE_TRANSFORMS,
    PRE_CLIP_TRANSFORMS,
    Y_TRANSFORMS,
    get_train_target_fn,
    total_ratio,
)

# Limits on the mean_correction="ratio" factor: beyond them the OOF totals say more about
# a broken model than about back-transform bias.
MEAN_RATIO_BOUNDS = (0.1, 10.0)


@dataclass
class FinalModel:
    """
    Fitted model ready for inference on new data.

    Attributes:
        estimator:        Sklearn-compatible estimator fitted on the full training set.
        feature_names:    Ordered list of features the model was trained on.
        task_type:        TaskType.CLASSIFICATION or TaskType.REGRESSION.
        requires_scaling: Whether StandardScaler was applied before fitting.
        scaler:           Fitted StandardScaler (None when requires_scaling is False).
        best_model_name:  Display name of the winning model (registry name or custom).
        best_params:      Step-4 overrides set on top of the winning estimator for the
                          final fit; {} or None when there were none. The full
                          configuration is estimator.get_params().
        conformal:        Global conformal calibrator built from out-of-fold residuals;
                          powers predict_interval / predict_set. None when no calibration
                          was available (e.g. partial pipeline run).
        y_transform:      Name of the y-transform applied during training (e.g. "log"),
                          or None. predict() and predict_interval() invert it, so both
                          return the original scale; estimator.predict() stays in the
                          transformed space. See preprocessing/transforms.py.
        local_conformal:  Space-time block-local conformal calibrator. Used instead of
                          `conformal` when coords/times are passed to predict_interval/
                          predict_set, giving per-sample thresholds. None unless the run
                          had coordinates and a spatial splitter.
        variogram:        Fitted VariogramResult describing the spatial autocorrelation
                          range of the model's residuals (diagnostic only; not used in
                          prediction). None when coords were absent or fitting failed.
        applicability:    Area of applicability (Meyer & Pebesma 2021) fitted on the CV rows;
                          powers area_of_applicability(). None when no CV folds were
                          available or fitting failed.
        mean_ratio:       Factor predict() multiplies back-transformed predictions by, from
                          PipelineConfig.mean_correction="ratio". 1.0 applies no correction.
                          Conformal scores are built on the corrected predictions, so
                          predict_interval() matches predict().
        versions:         Package versions that saved the model (h2ml, Python, scikit-learn,
                          …), set by load(); None for an unsaved model or a save made before
                          versions were recorded.

    Examples:
        >>> final = result.build_final_model()
        >>> final.predict(X_new_df)
        >>> final.save("models/final_model.pkl")
        >>> final = FinalModel.load("models/final_model.pkl")
    """

    estimator: Any
    feature_names: list[str]
    task_type: TaskType
    requires_scaling: bool = False
    scaler: Optional[Any] = None
    best_model_name: Optional[str] = None
    best_params: Optional[dict] = field(default=None)
    conformal: Optional[ConformalCalibration] = field(default=None)
    y_transform: Optional[str] = None
    local_conformal: Optional[LocalConformalCalibration] = field(default=None)
    variogram: Optional[Any] = field(default=None)  # VariogramResult — imported lazily
    applicability: Optional[ApplicabilityDomain] = field(default=None)
    mean_ratio: float = 1.0
    versions: Optional[dict] = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict on new data.

        Args:
            X: DataFrame (columns are aligned by name) or ndarray
                (columns must match feature_names order).

        Returns:
            1-D array of predictions, in the original y scale when the pipeline
            used a y-transform, multiplied by mean_ratio.
        """
        y_hat = self.estimator.predict(self._prepare(X))
        inverse_fn = INVERSE_TRANSFORMS.get(self.y_transform) if self.y_transform else None
        return inverse_fn(y_hat) * self.mean_ratio if inverse_fn is not None else y_hat

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (classification only).

        Args:
            X: DataFrame (columns aligned by name) or ndarray (columns must
                match feature_names order).

        Returns:
            Binary:     1-D array of positive-class probabilities.
            Multiclass: 2-D array of shape (n_samples, n_classes).

        Raises:
            ValueError: If the model was trained for a regression task.
        """
        if self.task_type != TaskType.CLASSIFICATION:
            raise ValueError("predict_proba is only available for classification tasks.")
        proba = self.estimator.predict_proba(self._prepare(X))
        if proba.shape[1] == 2:
            return proba[:, 1]
        return proba

    def predict_interval(
        self,
        X: pd.DataFrame | np.ndarray,
        alpha: float = 0.10,
        coords: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Conformal prediction interval for each sample (regression only).

        The interval is centred on the point estimate and has width 2q, where q
        is the conformal threshold calibrated from out-of-fold residuals.
        Coverage is guaranteed to be ≥ 1-alpha in expectation.

        When coords and/or times are provided and the model has a
        LocalConformalCalibration, q varies per sample based on the nearest
        spatial block's residual distribution, giving wider intervals in
        high-error regions and narrower ones where the model is well calibrated.

        Note: bounds are always in the original y scale, like predict(). q is
        calibrated on original-scale OOF residuals, so do not apply the inverse
        transform to the returned bounds.

        Args:
            X:      Input features (DataFrame or ndarray).
            alpha:  Miscoverage level. Default 0.10 → 90% prediction intervals.
            coords: (n_samples, 2) spatial coordinates. Enables local calibration.
            times:  (n_samples,) datetime64[D] or YYYY-MM-DD strings. Enables
                    temporal calibration.

        Returns:
            (lower, upper) as a pair of 1-D arrays.

        Raises:
            ValueError: If the model is not a regression model, or if no
                conformal calibration is attached (rebuild via
                result.build_final_model() after a full pipeline run).
        """
        if self.task_type != TaskType.REGRESSION:
            raise ValueError("predict_interval is only available for regression tasks.")
        if self.conformal is None:
            raise ValueError(
                "No conformal calibration available. "
                "Rebuild FinalModel via result.build_final_model() after a full pipeline run."
            )
        # q is calibrated on original-scale residuals of the corrected predictions
        # (CV inverse-transforms before storing them), so it applies to predict()'s output.
        y_hat = self.predict(X)
        if (coords is not None or times is not None) and self.local_conformal is not None:
            q = self.local_conformal.threshold(alpha, coords=coords, times=times)
        else:
            q = self.conformal.threshold(alpha)
        return y_hat - q, y_hat + q

    def predict_set(
        self,
        X: pd.DataFrame | np.ndarray,
        alpha: float = 0.10,
        coords: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
    ) -> list[np.ndarray]:
        """
        Conformal prediction set for each sample (classification only).

        Each prediction set contains the classes that are plausible given the
        coverage guarantee. A singleton set means the model is confident; a
        larger set means it is uncertain.

        Coverage guarantee: the true label is in the prediction set with
        probability ≥ 1-alpha.

        Nonconformity score per class k: 1 - p_k. Class k is included in the
        set when its score does not exceed the calibrated threshold q.

        When coords and/or times are provided and the model has a
        LocalConformalCalibration, q varies per sample.

        Args:
            X:      Input features (DataFrame or ndarray).
            alpha:  Miscoverage level. Default 0.10 → 90% coverage sets.
            coords: (n_samples, 2) spatial coordinates. Enables local calibration.
            times:  (n_samples,) datetime64[D] or YYYY-MM-DD strings.

        Returns:
            List of arrays of class labels, one per sample.

        Raises:
            ValueError: If the model is not a classification model, or if no
                conformal calibration is attached (rebuild via
                result.build_final_model() after a full pipeline run).
        """
        if self.task_type != TaskType.CLASSIFICATION:
            raise ValueError("predict_set is only available for classification tasks.")
        if self.conformal is None:
            raise ValueError(
                "No conformal calibration available. "
                "Rebuild FinalModel via result.build_final_model() after a full pipeline run."
            )
        p = self.predict_proba(X)  # 1-D for binary, 2-D for multiclass
        classes = self.estimator.classes_

        if (coords is not None or times is not None) and self.local_conformal is not None:
            q_arr = self.local_conformal.threshold(alpha, coords=coords, times=times)
        else:
            q_arr = np.full(len(p) if p.ndim == 1 else p.shape[0], self.conformal.threshold(alpha))

        sets = []
        if p.ndim == 1:
            for pi, q in zip(p, q_arr, strict=True):
                labels = []
                if pi <= q:
                    labels.append(classes[0])
                if 1 - pi <= q:
                    labels.append(classes[1])
                sets.append(np.array(labels))
        else:
            for row, q in zip(p, q_arr, strict=True):
                labels = [classes[k] for k in range(len(classes)) if 1 - row[k] <= q]
                sets.append(np.array(labels))
        return sets

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def area_of_applicability(self, X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Dissimilarity index and area-of-applicability mask for new rows.

        DI is the distance to the nearest training row in importance-weighted,
        standardised feature space, relative to the mean distance between training
        rows. Rows with DI above the threshold calibrated on the CV folds lie in
        feature combinations the model never learned from: their predictions and
        conformal intervals are not backed by the CV estimate.

        Args:
            X: DataFrame (columns aligned by name) or ndarray in feature_names order.

        Returns:
            (di, inside) — float DI per row and a boolean mask, True inside the AOA.

        Raises:
            ValueError: If the model has no applicability domain.
        """
        if self.applicability is None:
            raise ValueError(
                "No area of applicability available. Rebuild the FinalModel via result.build_final_model()."
            )
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_names].to_numpy()
        di = self.applicability.dissimilarity(np.asarray(X))
        return di, di <= self.applicability.threshold

    def save(self, path: str | Path) -> None:
        """
        Persist to *path* (single .pkl file via joblib). Parent directory is created if needed.

        The package versions go beside it, in ``<path>.versions.json``.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        write_versions(_versions_path(path))

    @classmethod
    def load(cls, path: str | Path) -> "FinalModel":
        """
        Reload a FinalModel saved with :meth:`save`.

        Warns, before unpickling, when it was saved with another h2ml or scikit-learn.

        WARNING: only load files from trusted sources — joblib uses pickle,
        which executes arbitrary code on deserialisation.
        """
        path = Path(path)
        saved = read_versions(_versions_path(path))
        check_versions(saved, f"FinalModel '{path}'")
        model = joblib.load(path)
        model.versions = saved
        return model

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _prepare(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Align columns and apply scaling if required."""
        if isinstance(X, pd.DataFrame):
            X = X[self.feature_names].to_numpy()
        X = np.asarray(X)
        if self.requires_scaling and self.scaler is not None:
            X = self.scaler.transform(X)
        return X  # type: ignore

    def __repr__(self) -> str:
        return (
            f"FinalModel("
            f"model={self.best_model_name!r}, "
            f"n_features={len(self.feature_names)}, "
            f"task={self.task_type.value!r})"
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _versions_path(model_path: Path) -> Path:
    """Where FinalModel.save records package versions: beside the pickle, as <name>.versions.json."""
    return model_path.with_name(model_path.name + ".versions.json")


def _build_conformal_calibration(result, classes=None, mean_ratio: float = 1.0) -> Optional[ConformalCalibration]:
    """
    Build a ConformalCalibration from the holdout residuals when a holdout was scored
    (split conformal — no selection step saw those rows), otherwise from the
    out-of-fold predictions in best_cv_result.

    Regression:          nonconformity score = |y_test - mean_ratio * y_pred_test|
    Binary classification:   nonconformity score = 1 - p(true_class)
    Multiclass classification: nonconformity score = 1 - p(true_class),
        looked up via the classes array from estimator.classes_.

    Returns None when no CV result is available or when the class mapping
    cannot be resolved for multiclass folds.
    """
    cv = getattr(result, "holdout_cv_result", None) or result.best_cv_result
    if cv is None or not cv.folds:
        return None

    task_type = cv.task_type

    if task_type == TaskType.REGRESSION:
        scores = np.concatenate([np.abs(f.y_test - mean_ratio * f.y_pred_test) for f in cv.folds])
    else:
        sample_scores = []
        for f in cv.folds:
            fold_scores = _classification_scores(f, classes)
            if fold_scores is None:
                return None
            sample_scores.append(fold_scores)
        scores = np.concatenate(sample_scores)

    return ConformalCalibration(
        scores=np.sort(scores),
        n=len(scores),
        task_type=task_type,
    )


def _classification_scores(f: Any, classes: Optional[Any]) -> Optional[np.ndarray]:
    """
    Compute per-sample nonconformity scores for one classification fold.

    Binary:     score = 1 - p(true_class)
    Multiclass: score = 1 - p(true_class), looked up via classes array.

    Returns None when the class mapping cannot be resolved (multiclass only).
    """
    from loguru import logger

    if f.y_prob_test.ndim == 1:
        # y_prob_test holds P(classes[1]) — cv.py stores proba[:, 1]. Resolve the
        # positive label from classes_ so non-{0,1} binary encodings (e.g. {1, 2})
        # score correctly; fall back to 1 when classes are unavailable.
        pos_label = classes[1] if classes is not None and len(classes) == 2 else 1
        return np.where(f.y_test == pos_label, 1.0 - f.y_prob_test, f.y_prob_test)

    if classes is None:
        logger.warning(
            "Conformal calibration skipped: multiclass folds require "
            "estimator.classes_ to map labels to probability columns."
        )
        return None
    label_to_idx = {c: i for i, c in enumerate(classes)}
    try:
        col_idx = np.array([label_to_idx[label] for label in f.y_test])
    except KeyError as e:
        logger.warning(f"Conformal calibration skipped: y_test contains label {e} not found in estimator.classes_.")
        return None
    return 1.0 - f.y_prob_test[np.arange(len(col_idx)), col_idx]


def _build_local_conformal(
    result: "PipelineResult",
    coords: Optional[np.ndarray],
    times: Optional[np.ndarray],
    metric: str,
    min_block_n: int = 20,
    min_compound_n: int = 5,
    classes: Optional[Any] = None,
    time_bin_resolution: str = "month",
    oof_scores: Optional[np.ndarray] = None,
    mean_ratio: float = 1.0,
) -> Optional[LocalConformalCalibration]:
    """
    Build a LocalConformalCalibration from OOF residuals.

    Residuals are partitioned by spatial block (from splitter.block_id_) and,
    when times are provided, additionally by time bin to form compound
    (block × time_bin) cells.

    By default, per-sample nonconformity scores are derived from
    result.best_cv_result (absolute residuals for regression, 1 - p(true) for
    classification). Pass oof_scores to override with externally computed,
    sample-indexed scores — e.g. the combined delta residuals from
    _delta_oof_residuals — so the local calibrator matches the global one's scale.

    Requires result.splitter to have a block_id_ attribute — set by both
    SpatialBlockSplitter and SPCVSplitter. Returns None when the splitter is
    absent (e.g. a result saved before the splitter was persisted), is a plain KFold, or when fewer
    than 2 spatial blocks are represented in the OOF data.

    Args:
        result:              PipelineResult with splitter and best_cv_result.
        coords:              (n_samples, 2) spatial coordinates, or None.
        times:               (n_samples,) dates as datetime64[D] or strings, or None.
        metric:              "euclidean" or "haversine" for k-NN lookup.
        min_block_n:         Minimum OOF samples for a spatial block to use its own
                             scores (level 2 fallback).
        min_compound_n:      Minimum OOF samples for a compound cell to be used
                             (level 1). Lower than min_block_n because compound cells
                             are smaller by construction.
        classes:             estimator.classes_ for multiclass classification scoring.
        time_bin_resolution: "month" (1–12) or "season" (0–3). Only used when
                             times is not None.
        mean_ratio:          FinalModel.mean_ratio; regression residuals are taken from
                             the corrected predictions. Ignored with oof_scores.

    Block assignment at inference uses nearest-OOF-sample lookup in a jointly
    normalised context space [lat, lon, sin_doy, cos_doy, year], so the
    threshold adapts to both location and season. When only spatial context is
    supplied with metric="haversine", the k-NN runs in haversine space instead.
    """
    from loguru import logger

    splitter = result.splitter
    if splitter is None or not hasattr(splitter, "block_id_"):
        return None
    cv = result.best_cv_result
    if cv is None or not cv.folds:
        return None

    block_id_all: np.ndarray = splitter.block_id_
    task_type = cv.task_type

    if oof_scores is not None:
        # Caller-supplied, sample-indexed nonconformity scores (e.g. combined delta
        # residuals). Finite entries define the OOF set; NaNs mark uncovered samples.
        oof_scores = np.asarray(oof_scores, dtype=float)
        indices = np.where(np.isfinite(oof_scores))[0]
        if indices.size == 0:
            return None
        scores_arr = oof_scores[indices]
    else:
        # OOF test folds are disjoint, so concatenating their (index, score) arrays in
        # fold order reproduces the previous dict's insertion-ordered keys/values
        # without the per-sample Python loop.
        idx_parts: list[np.ndarray] = []
        score_parts: list[np.ndarray] = []
        for f in cv.folds:
            if task_type == TaskType.REGRESSION:
                fold_scores: Optional[np.ndarray] = np.abs(f.y_test - mean_ratio * f.y_pred_test)
            else:
                fold_scores = _classification_scores(f, classes)
                if fold_scores is None:
                    return None
            idx_parts.append(np.asarray(f.test_idx, dtype=int))
            score_parts.append(np.asarray(fold_scores, dtype=float))

        indices = np.concatenate(idx_parts) if idx_parts else np.array([], dtype=int)
        if indices.size == 0:
            return None
        scores_arr = np.concatenate(score_parts)
    block_ids = block_id_all[indices]

    unique_blocks = np.unique(block_ids)
    block_to_idx = {int(bid): i for i, bid in enumerate(unique_blocks)}
    scores_by_block = [np.sort(scores_arr[block_ids == bid]) for bid in unique_blocks]
    oof_block_indices = np.array([block_to_idx[int(b)] for b in block_ids])

    oof_coords = coords[indices] if coords is not None else None
    oof_times = times[indices] if times is not None else None

    use_haversine = metric == "haversine" and times is None and coords is not None

    if use_haversine:
        assert oof_coords is not None  # use_haversine implies coords is not None
        oof_context_scaled = np.deg2rad(oof_coords)
        context_mean = np.zeros(2)
        context_std = np.ones(2)
    else:
        from sklearn.preprocessing import StandardScaler

        oof_context = _build_context(oof_coords, oof_times)
        scaler = StandardScaler().fit(oof_context)
        oof_context_scaled = scaler.transform(oof_context)
        context_mean = scaler.mean_
        context_std = scaler.scale_

    n_blocks = len(unique_blocks)
    if n_blocks < 2:
        logger.warning("Local conformal calibration skipped: fewer than 2 spatial blocks found in OOF data.")
        return None

    # Build compound (spatial block, time bin) score distributions when times are available
    compound: Optional[dict] = None
    _resolution: Optional[str] = None
    if oof_times is not None:
        bins = _time_bin(oof_times, time_bin_resolution)
        raw_compound: dict = {}
        for bi, tb, score in zip(oof_block_indices, bins, scores_arr, strict=True):
            raw_compound.setdefault((int(bi), int(tb)), []).append(float(score))
        compound = {k: np.sort(v) for k, v in raw_compound.items()}
        _resolution = time_bin_resolution

    return LocalConformalCalibration(
        scores_by_block=scores_by_block,
        oof_context_scaled=oof_context_scaled,
        oof_block_indices=oof_block_indices,
        context_mean=context_mean,
        context_std=context_std,
        fallback_scores=np.sort(scores_arr),
        metric=metric,
        min_block_n=min_block_n,
        min_compound_n=min_compound_n,
        has_coords=coords is not None,
        has_times=times is not None,
        compound_scores=compound,
        time_bin_resolution=_resolution,
    )


def _mean_ratio(result: "PipelineResult", task_type: TaskType) -> float:
    """
    Factor for result.mean_correction: observed over predicted total on the selected
    configuration's out-of-fold rows, clamped to MEAN_RATIO_BOUNDS. 1.0 when the option is
    off, or for a task or transform it doesn't apply to.
    """
    from loguru import logger

    if (
        getattr(result, "mean_correction", None) != "ratio"
        or task_type != TaskType.REGRESSION
        or result.y_transform not in MEAN_CORRECTABLE_TRANSFORMS
    ):
        return 1.0
    oof_preds, oof_labels = result.oof_predictions, result.oof_labels
    ratio = None if oof_preds is None or oof_labels is None else total_ratio(oof_labels, oof_preds)
    if ratio is None:
        logger.warning("mean_correction skipped: the out-of-fold totals aren't available or aren't positive.")
        return 1.0
    clamped = float(np.clip(ratio, *MEAN_RATIO_BOUNDS))
    if clamped != ratio:
        logger.warning(f"mean_correction: ratio {ratio:.3g} clamped to {clamped:.3g}; check the model's predictions.")
    return clamped


def build_final_model(result: "PipelineResult") -> FinalModel:
    """
    Fit the overall best model on the full training dataset and return a
    FinalModel ready for inference.

    Picks the correct feature store (reduced or full) via best_feature_stage,
    applies StandardScaler when the model requires it, and fits
    clone(result.best_base_estimator) with best_params set on top — the same
    estimator CV validated. Results saved before best_base_estimator existed are
    rebuilt from the model registry instead.

    Args:
        result: PipelineResult from H2MLPipeline.run().

    Returns:
        FinalModel instance.

    Raises:
        ValueError: If the result is incomplete (no step-1 CV result, no
            best_model_name, or the chosen feature store is missing), or, for a
            legacy result without best_base_estimator, if best_model_name is not
            present in the registry.
    """
    from h2ml.utils.registry import CLASSIFIER_REGISTRY, REGRESSOR_REGISTRY

    # Explicit precondition checks (not asserts) — build_final_model is public via
    # result.build_final_model(), so a partial result must fail with a clear message
    # rather than an opaque error (and asserts vanish under python -O).
    if result.step1_cv_result is None:
        raise ValueError("Cannot build final model: result has no step-1 CV result. Run the pipeline first.")
    if result.best_model_name is None:
        raise ValueError("Cannot build final model: result.best_model_name is not set. Run the pipeline first.")
    task_type = result.step1_cv_result[0].task_type

    feature_stage = result.best_feature_stage or result.best_stage
    store = result.features_reduced if feature_stage == "reduced" else result.features
    if store is None:
        raise ValueError(f"Cannot build final model: the '{feature_stage}' feature store is missing from the result.")
    cv_store = store  # rows the CV (and so the OOF predictions) ran on
    holdout_store = getattr(result, "holdout_store", None)
    if holdout_store is not None and getattr(result, "holdout_refit", "dev") == "all" and result.features is not None:
        # Refit on dev + holdout rows, in the winner's y-space and feature set.
        store = stage_store(concat_stores(result.features, holdout_store), result.y_transform, store.feature_names)

    if result.best_base_estimator is not None:
        # The estimator CV ran (constructor args and injected class_weight included);
        # best_params are step-4 overrides on top of it.
        estimator = clone(result.best_base_estimator)
        if result.best_params:
            estimator.set_params(**result.best_params)
        requires_scaling = result.best_requires_scaling
    else:
        # Legacy results: rebuild from the registry, where best_params hold full kwargs.
        registry = CLASSIFIER_REGISTRY if task_type == TaskType.CLASSIFICATION else REGRESSOR_REGISTRY
        entry = registry.get(result.best_model_name)
        if entry is None:
            raise ValueError(
                f"Model '{result.best_model_name}' not found in registry. Was it removed after the pipeline ran?"
            )
        # Without best_params, re-apply the weights CV ran with, or the deployed
        # model would differ from the validated one.
        if result.best_params:
            estimator = entry.model_cls(**result.best_params)
        else:
            kwargs = dict(entry.default_kwargs)
            if result.class_weight_balanced and entry.supports_class_weight:
                kwargs["class_weight"] = "balanced"
            estimator = entry.model_cls(**kwargs)
        requires_scaling = entry.requires_scaling

    X = store.X
    scaler = None
    if requires_scaling:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    # The refit target must be in the same y-space the winning model was validated
    # in. The "default" feature stage keeps the raw input store, so when a
    # y-transform won the sweep the transform is re-applied here — otherwise the
    # deployed model would differ from the CV winner and predict() would invert
    # an already original-scale output.
    y_fit = store.y
    if result.y_transform and store.y_transform is None:
        transformed = Y_TRANSFORMS[result.y_transform](store.y)
        # win* transforms return None when there is nothing to clip — only the clipping
        # is skipped: predictions are still inverted with the log/sqrt step underneath
        y_fit = PRE_CLIP_TRANSFORMS[result.y_transform](store.y) if transformed is None else transformed
    else:
        # Winsorize-based transform stores hold y before clipping (the limit is fitted
        # per CV fold) — clip here with the limit fitted on the full training set.
        fit_target = get_train_target_fn(store.y_transform)
        if fit_target is not None:
            y_fit = fit_target(store.y)

    estimator.fit(X, y_fit)

    classes = getattr(estimator, "classes_", None)
    mean_ratio = _mean_ratio(result, task_type)

    local_conformal: Optional[LocalConformalCalibration] = None
    variogram = None
    if holdout_store is not None:
        # Block-local thresholds need residuals spread over every spatial block; the holdout
        # covers only a few, and the dev OOF residuals carry the selection bias it removes.
        from loguru import logger

        logger.info("Local conformal calibration skipped: a holdout was used — global holdout calibration applies.")
    elif result.splitter is not None and (store.coords is not None or store.times is not None):
        local_conformal = _build_local_conformal(
            result,
            coords=store.coords,
            times=store.times,
            metric=result.spatial_cv_metric,
            time_bin_resolution=result.time_bin_resolution,
            classes=classes,
            mean_ratio=mean_ratio,
        )
    if cv_store.coords is not None:
        oof_preds = result.oof_predictions
        oof_labels = result.oof_labels
        if oof_preds is not None and oof_labels is not None and oof_preds.ndim == 1:
            variogram = _fit_variogram(
                cv_store.coords, mean_ratio * oof_preds - oof_labels, metric=result.spatial_cv_metric
            )

    return FinalModel(
        estimator=estimator,
        feature_names=store.feature_names,
        task_type=task_type,
        requires_scaling=requires_scaling,
        scaler=scaler,
        best_model_name=result.best_model_name,
        best_params=result.best_params,
        conformal=_build_conformal_calibration(result, classes=classes, mean_ratio=mean_ratio),
        y_transform=result.y_transform,
        local_conformal=local_conformal,
        variogram=variogram,
        applicability=_build_applicability(result, cv_store),
        mean_ratio=mean_ratio,
    )


def _fit_variogram(coords: np.ndarray, residuals: np.ndarray, metric: str) -> Optional[Any]:
    """Fit the diagnostic variogram on the finite signed residuals; None when under 10 remain or the fit fails."""
    valid = np.isfinite(residuals)
    if valid.sum() < 10:
        return None
    from h2ml.utils.variogram import autocorrelation_range

    try:
        return autocorrelation_range(coords[valid], residuals[valid], metric=metric)
    except Exception as e:
        from loguru import logger

        logger.debug(f"Variogram fit skipped (diagnostic only): {e}")
        return None


def _build_applicability(result: "PipelineResult", store: PipelineData) -> Optional[ApplicabilityDomain]:
    """
    Fit the area of applicability on the CV rows of the deployed feature set.

    Fold ids come from the winning CV result (so a spatial run calibrates the
    threshold on spatial folds) and feature weights from step 2's SHAP importance
    when available. Returns None — with a warning — when it cannot be fitted.
    """
    from loguru import logger

    cv = result.best_cv_result
    if cv is None or not cv.folds:
        return None
    fold_ids = np.full(store.n_samples, -1)
    train_rows = {}
    for k, fold in enumerate(cv.folds):
        fold_ids[fold.test_idx] = k
        if fold.train_idx.size:
            train_rows[k] = fold.train_idx
    importance = getattr(result.selector, "feature_importance_", None)
    weights = None
    if isinstance(importance, pd.Series) and not importance.empty:
        weights = importance.reindex(store.feature_names).fillna(0.0).to_numpy()
    try:
        return build_applicability_domain(store.X, store.feature_names, fold_ids, weights, train_rows=train_rows)
    except ValueError as e:
        logger.warning(f"Area of applicability skipped: {e}")
        return None


# ---------------------------------------------------------------------------
# Delta model — two-component presence × abundance
# ---------------------------------------------------------------------------


def _delta_oof_residuals(
    clf_result: "PipelineResult",
    reg_result: "PipelineResult",
    reg_final: FinalModel,
    X_full: "pd.DataFrame | np.ndarray",
    y_full: np.ndarray,
    positive_indices: np.ndarray,
    signed: bool = False,
) -> Optional[np.ndarray]:
    """
    Sample-indexed combined delta OOF residuals: |y_full - (P_oof × count_hat)|.

    With ``signed=True`` it returns ``P_oof × count_hat - y_full`` instead (the
    variogram's input); the warnings and NaN positions are the same.

    The returned array has length len(y_full) and is indexed by original sample
    position, with NaN where a residual is unavailable (e.g. a failed CV fold). It is
    the shared basis for both the global (ConformalCalibration) and the space-time
    local (LocalConformalCalibration) delta calibrators, so both are calibrated on the
    same count-scale residuals.

    P_oof (all N samples) comes from clf_result.best_cv_result.
    count_oof_pos (positive samples, already inverse-transformed by CV) comes from
    reg_result.best_cv_result. For zero-count samples the regressor is called as a
    regular predictor (not OOF).

    Pass X_full as a DataFrame (with all feature column names) when the clf and reg
    were trained on different feature sets — reg_final.predict selects its own columns.

    Args:
        clf_result:       Fitted classifier PipelineResult (supplies P_oof).
        reg_result:       Fitted regressor PipelineResult (supplies positive-sample
                          count OOF predictions, already inverse-transformed).
        reg_final:        Final regressor used to score zero-count samples.
        X_full:           Features for all N samples; pass a DataFrame when clf and
                          reg use different feature sets.
        y_full:           (N,) observed counts in the original scale.
        positive_indices: Indices of presence (count > 0) samples within X_full.

    Returns:
        (N,) float residual array (NaN where unavailable), or None when the required
        OOF predictions are unavailable (a warning is logged).
    """
    from loguru import logger

    clf_cv = clf_result.best_cv_result
    reg_cv = reg_result.best_cv_result

    if clf_cv is None or not clf_cv.folds:
        logger.warning("Delta conformal calibration skipped: no classifier CV folds available.")
        return None
    if reg_cv is None or not reg_cv.folds:
        logger.warning("Delta conformal calibration skipped: no regressor CV folds available.")
        return None

    n_full = len(y_full)

    P_oof = clf_cv.oof_predictions  # shape (n_full,) — 1D probabilities for binary
    if P_oof is None:
        logger.warning("Delta conformal calibration skipped: classifier OOF predictions unavailable.")
        return None
    if len(P_oof) != n_full:
        logger.warning(
            f"Delta conformal calibration skipped: classifier OOF length {len(P_oof)} "
            f"does not match y_full length {n_full}. Pass the same X/y the classifier was trained on."
        )
        return None

    # count_oof_pos: shape (n_pos,) — regressor OOF predictions, already inverse-transformed
    # (CV applies inverse_fn to y_pred_test before storing in FoldResult)
    count_oof_pos = reg_cv.oof_predictions
    if count_oof_pos is None:
        logger.warning("Delta conformal calibration skipped: regressor OOF predictions unavailable.")
        return None

    # count_oof_pos is indexed by position within the positive subset, but its
    # length is max(test_idx)+1 — shorter than n_pos when a failed CV fold held
    # the highest indices. Pad with NaN so those samples are excluded from the
    # residuals (warned about below) instead of crashing the assignment.
    n_pos = len(positive_indices)
    if len(count_oof_pos) > n_pos:
        logger.warning(
            f"Delta conformal calibration skipped: regressor OOF length {len(count_oof_pos)} "
            f"exceeds the {n_pos} positive samples. Pass the same positive_indices the "
            "regressor was trained on."
        )
        return None
    if len(count_oof_pos) < n_pos:
        count_oof_pos = np.concatenate([count_oof_pos, np.full(n_pos - len(count_oof_pos), np.nan)])

    # reg_final.predict below carries the mean correction; the stored OOF predictions don't.
    count_hat_full = np.full(n_full, np.nan)
    count_hat_full[positive_indices] = count_oof_pos * reg_final.mean_ratio

    # For zero-count samples, call the final regressor (not OOF)
    zero_mask = np.ones(n_full, dtype=bool)
    zero_mask[positive_indices] = False
    zero_indices = np.where(zero_mask)[0]
    if zero_indices.size > 0:
        # Slice preserving type: DataFrame slicing keeps column names so _prepare
        # can select the reg's feature subset when clf and reg have different features.
        X_zero = X_full.iloc[zero_indices] if isinstance(X_full, pd.DataFrame) else X_full[zero_indices]
        count_hat_full[zero_indices] = reg_final.predict(X_zero)

    delta_oof = P_oof * count_hat_full
    delta_resid = delta_oof - y_full
    n_excluded = int((~np.isfinite(delta_resid)).sum())
    if n_excluded:
        logger.warning(
            f"Delta conformal calibration: {n_excluded} samples excluded due to NaN (likely from failed CV folds)."
        )
    return delta_resid if signed else np.abs(delta_resid)


def _build_delta_conformal(
    clf_result: "PipelineResult",
    reg_result: "PipelineResult",
    reg_final: FinalModel,
    X_full: "pd.DataFrame | np.ndarray",
    y_full: np.ndarray,
    positive_indices: np.ndarray,
) -> Optional[ConformalCalibration]:
    """
    Build a global ConformalCalibration for the combined delta output using OOF predictions.

    Nonconformity score: |y_full - (P_oof × count_hat)|, computed by
    _delta_oof_residuals. Returns None when the required OOF predictions are
    unavailable (a warning is logged) or when no finite residual remains.

    Pass X_full as a DataFrame (with all feature column names) when the clf and reg
    were trained on different feature sets — reg_final.predict selects its own columns.
    """
    delta_resid = _delta_oof_residuals(clf_result, reg_result, reg_final, X_full, y_full, positive_indices)
    if delta_resid is None:
        return None
    valid = np.isfinite(delta_resid)
    if not valid.any():
        return None
    return ConformalCalibration(
        scores=np.sort(delta_resid[valid]),
        n=int(valid.sum()),
        task_type=TaskType.REGRESSION,
    )


@dataclass
class DeltaFinalModel:
    """
    Two-component delta model combining a presence/absence classifier and a
    count/abundance regressor.

    Prediction: P(present) × E(count | present)
    Conformal interval: [max(0, delta − q), delta + q]
    where q is calibrated from combined out-of-fold residuals on the full delta output.

    The regressor's predict() inverts its y-transform (if any), so the output is always
    in the original count scale — the multiplication P × count requires that scale.

    Attributes:
        clf:             Presence/absence classifier — supplies P(present).
        reg:             Count/abundance regressor — supplies E(count | present).
        conformal:       Conformal calibrator over the combined delta output (not the
                         components); powers predict_interval. None when no calibration
                         was built.
        local_conformal: Space-time block-local calibrator used when coords/times are
                         passed to predict_interval, giving per-sample thresholds. None
                         for non-spatial runs.
        variogram:       Fitted VariogramResult for the delta residuals (diagnostic
                         only; imported lazily). None when unavailable.
        versions:        Package versions that saved the model, set by load(); None for an
                         unsaved model or a save made before versions were recorded.

    Examples:
        >>> positive_idx = np.where(y_all > 0)[0]
        >>> delta = build_delta_final_model(clf_result, reg_result, X_all, y_all, positive_idx)
        >>> delta.save("models/sparrow_delta-model")
        >>> delta = DeltaFinalModel.load("models/sparrow_delta-model")
        >>> lower, upper = delta.predict_interval(X_new, alpha=0.10)
    """

    clf: FinalModel  # presence/absence classifier — supplies P(present)
    reg: FinalModel  # count/abundance regressor — supplies E(count | present)
    # Conformal calibrator over the combined delta output (not the components);
    # powers predict_interval. None when no calibration was built.
    conformal: Optional[ConformalCalibration] = field(default=None)
    # Space-time block-local calibrator used when coords/times are passed to
    # predict_interval, giving per-sample thresholds. None for non-spatial runs.
    local_conformal: Optional[LocalConformalCalibration] = field(default=None)
    variogram: Optional[Any] = field(default=None)  # VariogramResult — imported lazily
    versions: Optional[dict] = field(default=None, repr=False)

    def predict(self, X: "pd.DataFrame | np.ndarray") -> np.ndarray:
        """
        Delta prediction: P(present) × E(count | present).

        The result is in the original count scale. Pass a DataFrame to let each
        sub-model select its own features by name; pass an ndarray only when both
        models share the same feature set and column order.

        Args:
            X: Input features (DataFrame preferred; ndarray only when clf and reg
                share the same feature set and column order).

        Returns:
            1-D array of expected counts in the original scale.
        """
        return self.clf.predict_proba(X) * self.reg.predict(X)

    def predict_interval(
        self,
        X: "pd.DataFrame | np.ndarray",
        alpha: float = 0.10,
        coords: Optional[np.ndarray] = None,
        times: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Conformal prediction interval for each sample (count scale).

        Coverage is guaranteed for the full delta output, not each component
        separately. The lower bound is clipped at zero (counts are non-negative).

        When coords and/or times are provided and the model has a
        LocalConformalCalibration, q varies per sample.

        Args:
            X:      Input features.
            alpha:  Miscoverage level. Default 0.10 → 90% coverage.
            coords: (n_samples, 2) spatial coordinates. Enables local calibration.
            times:  (n_samples,) datetime64[D] or YYYY-MM-DD strings.

        Returns:
            (lower, upper) pair of 1-D arrays.

        Raises:
            ValueError: If no conformal calibration is attached (rebuild via
                build_delta_final_model() with positive_indices provided).
        """
        if self.conformal is None:
            raise ValueError(
                "No conformal calibration available. "
                "Rebuild via build_delta_final_model() with positive_indices provided."
            )
        delta = self.predict(X)
        if (coords is not None or times is not None) and self.local_conformal is not None:
            q = self.local_conformal.threshold(alpha, coords=coords, times=times)
        else:
            q = self.conformal.threshold(alpha)
        return np.maximum(0.0, delta - q), delta + q

    def save(self, path: "str | Path") -> None:
        """
        Persist to *path* (directory). Creates the directory if needed.
        Saves clf.pkl, reg.pkl, conformal.pkl, local_conformal.pkl, variogram.pkl and
        versions.json. Reload with DeltaFinalModel.load(path).
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        write_versions(path / "versions.json")
        joblib.dump(self.clf, path / "clf.pkl")
        joblib.dump(self.reg, path / "reg.pkl")
        if self.conformal is not None:
            joblib.dump(self.conformal, path / "conformal.pkl")
        if self.local_conformal is not None:
            joblib.dump(self.local_conformal, path / "local_conformal.pkl")
        if self.variogram is not None:
            joblib.dump(self.variogram, path / "variogram.pkl")

    @classmethod
    def load(cls, path: "str | Path") -> "DeltaFinalModel":
        """
        Reload a DeltaFinalModel saved with :meth:`save`.

        Warns, before unpickling, when it was saved with another h2ml or scikit-learn.

        WARNING: only load files from trusted sources — joblib uses pickle,
        which executes arbitrary code on deserialisation.
        """
        path = Path(path)
        saved = read_versions(path / "versions.json")
        check_versions(saved, f"DeltaFinalModel '{path}'")
        clf = joblib.load(path / "clf.pkl")
        reg = joblib.load(path / "reg.pkl")
        conformal_path = path / "conformal.pkl"
        conformal = joblib.load(conformal_path) if conformal_path.exists() else None
        lc_path = path / "local_conformal.pkl"
        local_conformal = joblib.load(lc_path) if lc_path.exists() else None
        vg_path = path / "variogram.pkl"
        variogram = joblib.load(vg_path) if vg_path.exists() else None
        return cls(
            clf=clf,
            reg=reg,
            conformal=conformal,
            local_conformal=local_conformal,
            variogram=variogram,
            versions=saved,
        )

    def __repr__(self) -> str:
        return (
            f"DeltaFinalModel("
            f"clf={self.clf.best_model_name!r}, "
            f"reg={self.reg.best_model_name!r}, "
            f"calibrated={self.conformal is not None})"
        )


def build_delta_final_model(
    clf_result: "PipelineResult",
    reg_result: "PipelineResult",
    X_full: "pd.DataFrame | np.ndarray",
    y_full: np.ndarray,
    positive_indices: np.ndarray,
) -> DeltaFinalModel:
    """
    Fit a DeltaFinalModel from a classifier and a regressor PipelineResult.

    Builds a clf FinalModel (all N samples) and a reg FinalModel (positive samples),
    then constructs a ConformalCalibration using combined OOF delta predictions
    following Option B — combined residual conformalization on the full output.

    Args:
        clf_result:       PipelineResult from the presence/absence classifier,
                          trained on all N samples.
        reg_result:       PipelineResult from the count regressor, trained on
                          positive-count samples (X_full[positive_indices]).
        X_full:           Feature matrix for ALL N samples. Pass a pandas DataFrame
                          (with all feature column names) when clf and reg have different
                          feature sets — the regressor will select its own columns by name.
        y_full:           Raw count targets for ALL N samples (0 for absence,
                          positive integer for presence).
        positive_indices: Integer indices into X_full / y_full identifying the
                          positive-count rows (i.e. those the regressor was trained on).

    Returns:
        DeltaFinalModel with clf, reg, and a combined ConformalCalibration.

    Examples:
        >>> positive_idx = np.where(y_all > 0)[0]
        >>> X_df = pd.DataFrame(X_all, columns=feature_names)
        >>> delta = build_delta_final_model(clf_result, reg_result, X_df, y_all, positive_idx)
        >>> delta.save("models/sparrow_delta-model")
    """
    clf_final = build_final_model(clf_result)
    reg_final = build_final_model(reg_result)

    # Combined delta OOF residuals (count scale), sample-indexed with NaN where
    # unavailable. Shared by the global and local calibrators so both are calibrated
    # on the same residuals — the local one must NOT fall back to the classifier's
    # probability-scale scores, which would miscalibrate count-scale intervals.
    signed_resid = _delta_oof_residuals(
        clf_result, reg_result, reg_final, X_full, y_full, positive_indices, signed=True
    )
    delta_resid = None if signed_resid is None else np.abs(signed_resid)

    conformal: Optional[ConformalCalibration] = None
    if delta_resid is not None:
        valid = np.isfinite(delta_resid)
        if valid.any():
            conformal = ConformalCalibration(
                scores=np.sort(delta_resid[valid]),
                n=int(valid.sum()),
                task_type=TaskType.REGRESSION,
            )

    # Local conformal: use clf_result's splitter (covers all N samples) and the same
    # delta residuals, partitioned by the clf store's spatial blocks / time bins.
    local_conformal: Optional[LocalConformalCalibration] = None
    _clf_stage = clf_result.best_feature_stage or clf_result.best_stage
    clf_store = clf_result.features_reduced if _clf_stage == "reduced" else clf_result.features
    if delta_resid is not None and clf_store is not None and clf_result.splitter is not None:
        if clf_store.coords is not None or clf_store.times is not None:
            local_conformal = _build_local_conformal(
                clf_result,
                coords=clf_store.coords,
                times=clf_store.times,
                metric=clf_result.spatial_cv_metric,
                time_bin_resolution=clf_result.time_bin_resolution,
                oof_scores=delta_resid,
            )

    # The classifier's own variogram describes probability-scale residuals; this one is
    # fitted on the count-scale delta residuals the intervals are calibrated on.
    variogram = None
    if signed_resid is not None and clf_store is not None and clf_store.coords is not None:
        if len(clf_store.coords) == len(signed_resid):
            variogram = _fit_variogram(clf_store.coords, signed_resid, metric=clf_result.spatial_cv_metric)

    return DeltaFinalModel(
        clf=clf_final,
        reg=reg_final,
        conformal=conformal,
        local_conformal=local_conformal,
        variogram=variogram,
    )
