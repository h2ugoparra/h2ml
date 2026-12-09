"""
h2ml/plots/plots.py

Visualization functions for PipelineResult, CVResult, and FeatureSelector.

Functions
---------
model_scores        — horizontal pointplot of per-fold metric scores
pipeline_scores     — model_scores across all three pipeline stages from a PipelineResult
cv_diagnostics      — classification or regression diagnostic panel
shap_importance     — horizontal bar chart of SHAP feature importance
shap_summary_plot   — SHAP beeswarm for the final best model (recomputes SHAP)
shap_dependence     — scatter + LOWESS (with bootstrap CI band) for top-N features
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
from loguru import logger
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import roc_auc_score, roc_curve

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_or_show(save_path: Optional[Path]) -> None:
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def _auto_hue(df: pd.DataFrame, prefer: list[str] | None = None) -> Optional[str]:
    """Return the first candidate column present in df, or None."""
    candidates = prefer or ["Y_transform", "Stage"]
    for col in candidates:
        if col in df.columns and df[col].nunique() > 1:
            return col
    return None


# ---------------------------------------------------------------------------
# Model scores
# ---------------------------------------------------------------------------


def model_scores(
    fold_df: pd.DataFrame,
    metric_col: str,
    hue: Optional[str] = None,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Horizontal pointplot of per-fold metric scores across models.

    Useful for comparing step1 or step3 results. Hue defaults to
    'Y_transform' (if present and varied) or 'Stage'.

    Args:
        fold_df:    Per-fold metrics DataFrame (output of compute_metrics_all()).
        metric_col: Column to plot, e.g. 'AUC_Test' or 'R2_Test'.
        hue:        Column to use as colour grouping. Auto-detected if None.
        title:      Plot title. Defaults to metric_col.
        save_path:  Path to save figure. If None, shows the plot.
    """
    df = fold_df.copy()
    hue_col = hue or _auto_hue(df)

    n_models = df["Model"].nunique()
    fig_h = max(4, n_models * 0.7 + 2)
    plt.figure(figsize=(10, fig_h))

    sns.pointplot(
        data=df,
        y="Model",
        x=metric_col,
        hue=hue_col,
        dodge=0.2,  # type: ignore
        linestyles="none",
        capsize=0.15,
        errorbar="sd",
        err_kws={"linewidth": 1},
        native_scale=False,
    )

    plt.title(title or metric_col)
    plt.xlabel("")
    plt.ylabel("")
    if hue_col:
        plt.legend(
            title="",
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
            frameon=False,
        )
    _save_or_show(save_path)


def pipeline_scores(
    result,
    metric_col: Optional[str] = None,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Compare model scores across all completed pipeline stages in one plot.

    Concats step1 (default), step3 (reduced), and step4 (optimized) fold
    DataFrames and calls model_scores with hue='Stage'.

    Args:
        result:     PipelineResult from H2MLPipeline.run().
        metric_col: Metric column to plot. If None, the run's selection metric
                    ('<result.metric>_Test'); falls back to 'AUC_Test' / 'R2_Test'
                    when result.metric is unset.
        title:      Plot title.
        save_path:  Path to save figure. If None, shows the plot.

    Raises:
        ValueError: If the result has no fold DataFrames to plot.
    """
    frames = [df for df in [result.step1_fold_df, result.step3_fold_df, result.step4_fold_df] if df is not None]
    if not frames:
        raise ValueError("PipelineResult has no fold DataFrames to plot.")

    combined = pd.concat(frames, ignore_index=True)

    if metric_col is None:
        run_col = f"{result.metric}_Test"
        if result.metric is not None and run_col in combined.columns:
            metric_col = run_col
        else:
            metric_col = "AUC_Test" if "AUC_Test" in combined.columns else "R2_Test"

    model_scores(
        combined,
        metric_col=metric_col,
        hue="Stage",
        title=title or metric_col,
        save_path=save_path,
    )


# ---------------------------------------------------------------------------
# CV diagnostics
# ---------------------------------------------------------------------------


def cv_diagnostics(
    cv_result,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Diagnostic panel pooling all folds from one or more CVResults.

    Accepts a single CVResult or a list of CVResults. When a list is passed
    (e.g. result.step1_cv_result), all folds from all models are pooled
    together into one diagnostic panel.

    Classification (3×2): predicted probability by class, log-loss by class,
    raw residuals vs predicted, residuals histogram, ROC curve, calibration.
    The ROC panel overlays per-fold curves and reports both the fold-mean AUC
    (the pipeline's AUC metric) and the pooled AUC; a pooled AUC well below the
    fold mean means fold models' probability scales are not comparable.
    Binary targets only — multiclass CVResults raise a clear error.

    Regression (2×2): observed vs predicted, residuals vs fitted,
    residuals histogram, QQ plot.

    Args:
        cv_result: CVResult or list[CVResult].
        title:     Panel title. Defaults to model name (single) or 'All Models' (list).
        save_path: Path to save figure. If None, shows the plot.

    Raises:
        ValueError: If a list is passed and none of the CVResults have folds, or
            if the classification CVResult holds multiclass probabilities.
    """
    from h2ml.core.base import TaskType

    if isinstance(cv_result, list):
        results = [r for r in cv_result if r.folds]
        if not results:
            raise ValueError("No CVResults with folds to plot.")
        task_type = results[0].task_type
        all_folds = [f for r in results for f in r.folds]
        main_title = title or "All Models"
    else:
        task_type = cv_result.task_type
        all_folds = cv_result.folds
        main_title = title or cv_result.model_name

    y_true = np.concatenate([f.y_test for f in all_folds])
    y_pred = np.concatenate([f.y_pred_test for f in all_folds])

    if task_type == TaskType.CLASSIFICATION:
        y_prob = np.concatenate([f.y_prob_test for f in all_folds])
        # The panel's log-loss/residual/ROC/calibration math assumes 1-D
        # positive-class probabilities with 0/1 labels; a 2-D matrix would crash
        # deep inside roc_curve with a cryptic message.
        if y_prob.ndim == 2:
            raise ValueError(
                "cv_diagnostics: the classification panel supports binary targets only, "
                f"but got a multiclass probability matrix with {y_prob.shape[1]} classes."
            )
        fold_scores = [(f.y_test, f.y_prob_test) for f in all_folds]
        _classification_diagnostics(y_true, y_prob, main_title, save_path, fold_scores)
    else:
        _regression_diagnostics(y_true, y_pred, main_title, save_path)


def _scorable_folds(fold_scores: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Folds with both classes in their test set.

    Single-class folds have no ROC curve or AUC — the metric computation
    records NaN for them, so they are left out of the fold mean too.
    """
    return [(y, p) for y, p in fold_scores if len(np.unique(y)) > 1]


def _fold_aucs(fold_scores: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    """Per-fold ROC AUC — what the pipeline averages for its AUC metric."""
    return [float(roc_auc_score(y, p)) for y, p in _scorable_folds(fold_scores)]


def _classification_diagnostics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    title: str,
    save_path: Optional[Path],
    fold_scores: list[tuple[np.ndarray, np.ndarray]],
) -> None:
    """
    3×2 classification diagnostic panel.

    The ROC panel shows each fold's curve next to the pooled one. Pooled AUC
    ranks all folds' probabilities together, so it drops below the fold mean
    (the pipeline's AUC) when fold models' probability scales differ — e.g.
    spatial folds with different prevalence.
    """
    ll = -(
        y_true * np.log(np.clip(y_prob, 1e-15, 1 - 1e-15))
        + (1 - y_true) * np.log(np.clip(1 - y_prob, 1e-15, 1 - 1e-15))
    )
    residuals = y_true - y_prob
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = sklearn_auc(fpr, tpr)

    df_pred = pd.DataFrame({"y": y_true, "y_prob": y_prob})
    df_pred["bin"] = pd.qcut(df_pred["y_prob"], q=10, duplicates="drop")
    calib = df_pred.groupby("bin", observed=True).agg(y_mean=("y", "mean"), y_prob_mean=("y_prob", "mean"))

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    fig.suptitle(title)

    # [0,0] Predicted probability by class
    sns.histplot(
        y_prob[y_true == 1],
        ax=axes[0, 0],
        label="Positive",
        color="steelblue",
        stat="density",
        kde=True,
        bins=50,
    )
    sns.histplot(
        y_prob[y_true == 0],
        ax=axes[0, 0],
        label="Negative",
        color="tomato",
        stat="density",
        kde=True,
        bins=50,
    )
    axes[0, 0].set_title("Predicted Probability by Class")
    axes[0, 0].set_xlabel("Predicted Probability")
    axes[0, 0].legend()

    # [0,1] Log-loss by class
    sns.histplot(
        ll[y_true == 1],
        ax=axes[0, 1],
        color="steelblue",
        label="Positive",
        kde=True,
        bins=50,
        alpha=0.5,
    )
    sns.histplot(
        ll[y_true == 0],
        ax=axes[0, 1],
        color="tomato",
        label="Negative",
        kde=True,
        bins=50,
        alpha=0.5,
    )
    axes[0, 1].set_title("Log Loss by Class")
    axes[0, 1].set_xlabel("Log Loss")
    axes[0, 1].legend()

    # [1,0] Residuals vs predicted probability
    axes[1, 0].scatter(y_prob, residuals, alpha=0.3, s=10)
    axes[1, 0].axhline(0, color="red", linestyle="--")
    axes[1, 0].set_title("Residuals vs Predicted Probability")
    axes[1, 0].set_xlabel("Predicted Probability")
    axes[1, 0].set_ylabel("Residuals")

    # [1,1] Residuals histogram
    sns.histplot(residuals, ax=axes[1, 1], kde=True, bins=50, color="steelblue", alpha=0.4)
    axes[1, 1].axvline(0, color="red", linestyle="--")
    axes[1, 1].set_title("Residuals Histogram")
    axes[1, 1].set_xlabel("Residuals")

    # [2,0] ROC curve
    fold_aucs = _fold_aucs(fold_scores)
    for i, (y_fold, p_fold) in enumerate(_scorable_folds(fold_scores)):
        fold_fpr, fold_tpr, _ = roc_curve(y_fold, p_fold)
        axes[2, 0].plot(fold_fpr, fold_tpr, color="grey", alpha=0.4, linewidth=1, label="Folds" if i == 0 else None)
    if fold_aucs:
        spread = f" ± {np.std(fold_aucs, ddof=1):.3f}" if len(fold_aucs) > 1 else ""
        axes[2, 0].plot([], [], " ", label=f"Fold mean AUC = {np.mean(fold_aucs):.3f}{spread}")
    axes[2, 0].plot(fpr, tpr, color="steelblue", linewidth=2, label=f"Pooled AUC = {roc_auc:.3f}")
    axes[2, 0].plot([0, 1], [0, 1], "r--")
    axes[2, 0].set_xlabel("False Positive Rate")
    axes[2, 0].set_ylabel("True Positive Rate")
    axes[2, 0].set_title("ROC Curve")
    axes[2, 0].legend()

    # [2,1] Calibration plot
    axes[2, 1].plot([0, 1], [0, 1], "r--")
    sns.scatterplot(data=calib, ax=axes[2, 1], x="y_prob_mean", y="y_mean", s=80)
    axes[2, 1].set_title("Calibration Plot")
    axes[2, 1].set_xlabel("Mean Predicted Probability")
    axes[2, 1].set_ylabel("Observed Frequency")

    _save_or_show(save_path)


def _regression_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    save_path: Optional[Path],
) -> None:
    """2×2 regression diagnostic panel."""
    residuals = y_true - y_pred

    if np.allclose(residuals, 0):
        logger.info(f"All residuals are ~0 for '{title}' — skipping diagnostics.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(title)

    # [0,0] Observed vs Predicted
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0, 0].scatter(y_true, y_pred, alpha=0.4, s=15)
    axes[0, 0].plot(lims, lims, "r--", lw=1.5)
    axes[0, 0].set_xlabel("Observed")
    axes[0, 0].set_ylabel("Predicted")
    axes[0, 0].set_title("Observed vs Predicted")

    # [0,1] Residuals vs Fitted
    axes[0, 1].scatter(y_pred, residuals, alpha=0.4, s=15)
    axes[0, 1].axhline(0, color="red", linestyle="--")
    axes[0, 1].set_xlabel("Fitted Values")
    axes[0, 1].set_ylabel("Residuals")
    axes[0, 1].set_title("Residuals vs Fitted")

    # [1,0] Residuals histogram
    sns.histplot(residuals, ax=axes[1, 0], kde=True, bins=30, color="steelblue")
    axes[1, 0].axvline(0, color="red", linestyle="--")
    axes[1, 0].set_xlabel("Residuals")
    axes[1, 0].set_title("Residuals Distribution")

    # [1,1] QQ plot
    stats.probplot(residuals, dist="norm", plot=axes[1, 1])
    axes[1, 1].set_title("QQ Plot of Residuals")

    _save_or_show(save_path)


# ---------------------------------------------------------------------------
# SHAP plots
# ---------------------------------------------------------------------------


def shap_importance(
    selector,
    n_features: Optional[int] = None,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Horizontal bar chart of mean absolute SHAP feature importance.

    Selected features are shown in blue; removed features are coloured by the step-2
    filter that dropped them (correlation, VIF, or min_importance_share).

    Args:
        selector:   Fitted FeatureSelector.
        n_features: Number of top features to display. Defaults to all.
        title:      Plot title.
        save_path:  Path to save figure. If None, shows the plot.
    """
    summary = selector.importance_summary()
    summary = summary.sort_values("importance", ascending=False)
    if n_features:
        summary = summary.head(n_features)

    summary = summary.sort_values("importance")  # ascending for horizontal bar
    if "removed_by" not in summary.columns:  # selector without recorded reasons
        summary["removed_by"] = [None if sel else "removed" for sel in summary["selected"]]
    categories = {
        None: ("steelblue", "Selected"),
        "correlated": ("lightgrey", "Removed (correlated)"),
        "vif": ("darkgrey", "Removed (VIF)"),
        "low_importance": ("#f2c18d", "Removed (low contribution)"),
        "removed": ("lightgrey", "Removed"),
    }
    reasons = [None if sel else reason for sel, reason in zip(summary["selected"], summary["removed_by"], strict=True)]
    colors = [categories[r][0] for r in reasons]

    fig_h = max(4, len(summary) * 0.35 + 1.5)
    fig, ax = plt.subplots(figsize=(9, fig_h))
    ax.barh(summary["feature"], summary["importance"], color=colors)
    ax.margins(y=0.01)
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title(title or "SHAP Feature Importance")

    # Legend
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(color=color, label=label) for key, (color, label) in categories.items() if key in set(reasons)
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False)

    _save_or_show(save_path)


def _lowess_with_ci(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    frac: float = 2.0 / 3.0,
    n_boot: int = 1000,
    ci: float = 95.0,
    n_grid: int = 100,
    random_state: int = 0,
) -> None:
    """
    Draw a LOWESS smoother with a bootstrap confidence band on *ax* (no seaborn).

    The line is a LOWESS fit of y on x. The band is the central *ci*% interval of the
    LOWESS curve re-fitted on *n_boot* bootstrap resamples of (x, y), evaluated on a
    shared x-grid; it reflects uncertainty in the location of the smoother, not the
    spread of the SHAP values (shown by the scatter). LOWESS adapts to arbitrary
    non-linear, non-monotonic shapes, which a global polynomial fit cannot.

    No-ops when there are fewer than three finite points or fewer than two distinct
    x-values; draws the line without a band if every resample degenerates.
    """
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if x.size < 3 or np.unique(x).size < 2:
        return

    grid = np.linspace(x.min(), x.max(), n_grid)
    # delta linearly interpolates LOWESS between points within 1% of the x-range,
    # keeping the per-fit cost low enough for n_boot resamples on large samples.
    delta = 0.01 * (x.max() - x.min())

    def _fit(xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        sm = lowess(ys, xs, frac=frac, delta=delta, return_sorted=True)
        return np.interp(grid, sm[:, 0], sm[:, 1])

    point = _fit(x, y)

    rng = np.random.default_rng(random_state)
    n = x.size
    boots = np.empty((n_boot, n_grid))
    valid = 0
    for _ in range(n_boot):
        sample = rng.integers(0, n, n)
        if np.unique(x[sample]).size < 2:
            continue
        boots[valid] = _fit(x[sample], y[sample])
        valid += 1

    ax.plot(grid, point, color=color, linewidth=2)
    if valid >= 2:
        tail = (100.0 - ci) / 2.0
        lower = np.nanpercentile(boots[:valid], tail, axis=0)
        upper = np.nanpercentile(boots[:valid], 100.0 - tail, axis=0)
        ax.fill_between(grid, lower, upper, color=color, alpha=0.2)


def shap_dependence(
    result,
    n_features: int = 6,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
    n_jobs: int = -1,
) -> None:
    """
    Scatter + LOWESS smoother (with a 95% bootstrap CI band) for the top-N features.

    Each panel shows the SHAP values for one feature against its value, overlaid with
    a LOWESS smoother and a 95% bootstrap confidence band around it. LOWESS is locally
    weighted, so it tracks complex non-linear and non-monotonic relationships that a
    global polynomial fit would miss.

    Refits the overall best model and recomputes SHAP values.

    Args:
        result:     PipelineResult from H2MLPipeline.run().
        n_features: Number of top features to plot (default 6, arranged in 2×3 grid).
        title:      Figure title.
        save_path:  Path to save figure. If None, shows the plot.
        n_jobs:     Worker processes for model-agnostic SHAP (SVC/SVR with non-linear
                    kernels, KNN, ...); values do not depend on it. Default -1 (all cores).
    """
    shap_values, importance, store = _compute_final_shap(result, n_jobs=n_jobs)
    feat_idx = {name: i for i, name in enumerate(store.feature_names)}
    top_features = importance.index[:n_features].tolist()

    ncols = min(3, n_features)
    nrows = int(np.ceil(n_features / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes_flat = list(np.array(axes).flat) if n_features > 1 else [axes]

    fig.suptitle(title or "SHAP Dependence Plots", fontsize=12, fontweight="bold")

    for ax, feat in zip(axes_flat, top_features, strict=False):
        idx = feat_idx.get(feat)
        if idx is None:
            ax.set_visible(False)
            continue

        x_vals = store.X[:, idx]
        shap_vals = shap_values[:, idx]

        ax.scatter(x_vals, shap_vals, alpha=0.3, c="#aed6dc", s=20)
        _lowess_with_ci(ax, x_vals, shap_vals, color="#f47a60")
        ax.set_xlabel(feat)
        ax.set_ylabel(f"SHAP ({feat})")

    # Hide unused axes
    for ax in axes_flat[len(top_features) :]:
        ax.set_visible(False)

    _save_or_show(save_path)


def _compute_final_shap(result, n_jobs: int = -1) -> tuple:
    """
    Build the FinalModel and compute SHAP values from it.

    Passes scaled X to the SHAP explainer when the model requires scaling,
    but returns the original store so display values remain on the original scale.

    Result is cached on result._final_shap_cache so subsequent calls within the
    same session (e.g. shap_summary_plot followed by shap_dependence) skip the
    expensive refit + SHAP recomputation.

    Returns (shap_values, feature_importance, store).
    """
    if getattr(result, "_final_shap_cache", None) is not None:
        return result._final_shap_cache

    from h2ml.core.feature_store import PipelineData
    from h2ml.features.shap_importance import get_shap_values
    from h2ml.pipeline.final_model import build_final_model

    final = build_final_model(result)

    feature_stage = result.best_feature_stage or result.best_stage
    store = result.features_reduced if feature_stage == "reduced" else result.features

    # If the model was trained on scaled X, SHAP must also receive scaled X
    if final.requires_scaling and final.scaler is not None:
        shap_store = PipelineData(
            X=final.scaler.transform(store.X),
            feature_names=store.feature_names,
            y=store.y,
        )
    else:
        shap_store = store

    shap_values, feature_importance = get_shap_values(final.estimator, shap_store, final.task_type, n_jobs=n_jobs)

    result._final_shap_cache = (shap_values, feature_importance, store)
    return result._final_shap_cache


def shap_summary_plot(
    result,
    save_path: Optional[Path] = None,
    n_jobs: int = -1,
) -> None:
    """
    SHAP beeswarm summary plot for the overall best model.

    Refits the best model (with optimized params when available) on the
    correct feature store and recomputes SHAP values.

    Args:
        result:    PipelineResult from H2MLPipeline.run().
        save_path: Path to save figure. If None, shows the plot.
        n_jobs:    Worker processes for model-agnostic SHAP (SVC/SVR with non-linear
                   kernels, KNN, ...); values do not depend on it. Default -1 (all cores).
    """
    import shap as _shap

    shap_values, _, store = _compute_final_shap(result, n_jobs=n_jobs)

    X_df = pd.DataFrame(store.X, columns=store.feature_names)
    import warnings

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*NumPy global RNG.*")
        _shap.summary_plot(shap_values, X_df, show=False)
    plt.gcf().set_size_inches(10, 6)

    _save_or_show(save_path)


def plot_spatial_blocks(
    splitter,
    lon_col: int = 1,
    lat_col: int = 0,
    save_path: Optional[Path] = None,
) -> None:
    """
    Two-panel scatter plot of spatial CV block and fold assignments.

    Left panel  — each point coloured by its compact block ID.
                  Reveals the grid resolution used internally by the splitter.
    Right panel — each point coloured by the fold it belongs to (0 … n_splits-1).
                  Shows exactly which geographic region is held out per fold.

    Args:
        splitter:  A fitted SpatialBlockSplitter instance.
        lon_col:   Column index in splitter.coords for longitude (default 1).
        lat_col:   Column index in splitter.coords for latitude  (default 0).
        save_path: Path to save figure. If None, shows the plot interactively.

    Examples:
        >>> coords = np.column_stack([lats, lons])
        >>> splitter = SpatialBlockSplitter(coords, n_splits=5, n_blocks_per_fold=5)
        >>> plot_spatial_blocks(splitter)
    """
    coords = splitter.coords
    block_id = splitter.block_id_
    fold_id = splitter._fold_of_sample

    lon = coords[:, lon_col]
    lat = coords[:, lat_col]

    n_blocks = int(block_id.max()) + 1
    n_folds = splitter.n_splits

    fig, (ax_block, ax_fold) = plt.subplots(1, 2, figsize=(14, 5))

    # --- Left: blocks ---
    block_cmap = plt.get_cmap("tab20" if n_blocks <= 20 else "turbo", n_blocks)
    sc_block = ax_block.scatter(
        lon,
        lat,
        c=block_id,
        cmap=block_cmap,
        vmin=-0.5,
        vmax=n_blocks - 0.5,
        s=18,
        linewidths=0,
    )
    cb_block = fig.colorbar(sc_block, ax=ax_block, pad=0.02)
    cb_block.set_label("Block ID")
    # One tick per block stays readable up to ~20 blocks; SPCV often has 100+, so thin them out
    if n_blocks <= 20:
        cb_block.set_ticks(range(n_blocks))
    else:
        ticks = np.asarray(MaxNLocator(nbins=10, integer=True).tick_values(0, n_blocks - 1))
        cb_block.set_ticks(ticks[(ticks >= 0) & (ticks <= n_blocks - 1)].tolist())  # out-of-range ticks stretch the bar
    ax_block.set_title(f"Spatial blocks  (n={n_blocks})")
    ax_block.set_xlabel("Longitude" if lon_col == 1 else f"coords[:, {lon_col}]")
    ax_block.set_ylabel("Latitude" if lat_col == 0 else f"coords[:, {lat_col}]")
    ax_block.set_aspect("equal", adjustable="datalim")

    # --- Right: folds ---
    fold_cmap = plt.get_cmap("tab10", n_folds)
    sc_fold = ax_fold.scatter(
        lon,
        lat,
        c=fold_id,
        cmap=fold_cmap,
        vmin=-0.5,
        vmax=n_folds - 0.5,
        s=18,
        linewidths=0,
    )
    cb_fold = fig.colorbar(sc_fold, ax=ax_fold, pad=0.02)
    cb_fold.set_label("Fold (test set)")
    cb_fold.set_ticks(range(n_folds))
    n_blocks = int(block_id.max()) + 1
    if hasattr(splitter, "n_blocks_per_fold"):
        block_info = f"n_blocks_per_fold={splitter.n_blocks_per_fold}"
    else:
        block_info = f"n_blocks={n_blocks}"
    ax_fold.set_title(f"Fold assignments  (n_splits={n_folds}, {block_info})")
    ax_fold.set_xlabel("Longitude" if lon_col == 1 else f"coords[:, {lon_col}]")
    ax_fold.set_ylabel("Latitude" if lat_col == 0 else f"coords[:, {lat_col}]")
    ax_fold.set_aspect("equal", adjustable="datalim")

    _save_or_show(save_path)


def plot_space_time_cells(
    fold_df: pd.DataFrame,
    title: Optional[str] = None,
    save_path: Optional[Path] = None,
) -> None:
    """
    Heatmap of space-time CV folds: one cell per spatial fold × year group, coloured by
    the rows a fold score depends on in its test set — the rarer class (classification,
    Test_rarer) or non-zero rows (regression, Test_nonzero) — and annotated with test and
    training counts (counted/rows). Shows at a glance which cells are too small or hold
    almost none of those rows.

    Args:
        fold_df:   PipelineResult.fold_summary() of a space-time run (needs Spatial_fold,
                   Year_group and Group_years).
        title:     Figure title. Defaults to "Space-time CV cells".
        save_path: Path to save figure. If None, shows the plot interactively.

    Raises:
        ValueError: If fold_df does not come from space-time CV.

    Examples:
        >>> plot_space_time_cells(result.fold_summary(), save_path="cells.png")
    """
    needed = {"Spatial_fold", "Year_group", "Group_years"}
    if not needed <= set(fold_df.columns):
        raise ValueError(f"fold_df needs {sorted(needed)} — a space-time run's fold_summary().")
    if "Test_rarer" in fold_df.columns:
        label, what = "rarer", "rarer-class rows"
    elif "Test_nonzero" in fold_df.columns:
        label, what = "nonzero", "non-zero rows"
    else:
        raise ValueError("fold_df needs Test_rarer or Test_nonzero — a fold_summary() table.")
    test_col, train_col = f"Test_{label}", f"Train_{label}"
    groups = fold_df.drop_duplicates("Year_group").sort_values("Year_group")
    grid = fold_df.pivot(index="Spatial_fold", columns="Year_group", values=test_col).sort_index()
    values = grid.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(1.8 * grid.shape[1] + 2.5, 1.1 * grid.shape[0] + 1.8))
    im = ax.imshow(values, cmap="viridis")
    threshold = np.nanmax(values) / 2 if np.isfinite(values).any() else 0
    for _, r in fold_df.iterrows():
        i = list(grid.index).index(r["Spatial_fold"])
        j = list(grid.columns).index(r["Year_group"])
        ax.text(
            j,
            i,
            f"test {r[test_col]}/{r['Test_rows']}\ntrain {r[train_col]}/{r['Train_rows']}",
            ha="center",
            va="center",
            fontsize=8,
            color="white" if r[test_col] < threshold else "black",
        )
    ax.set_xticks(range(grid.shape[1]), groups["Group_years"].tolist())
    ax.set_yticks(range(grid.shape[0]), [str(v) for v in grid.index])
    ax.set_xlabel("Year group (test)")
    ax.set_ylabel("Spatial fold (test)")
    ax.set_title(title or f"Space-time CV cells — {what} / rows")
    fig.colorbar(im, ax=ax, label=f"Test {what}")
    _save_or_show(save_path)
