"""
h2ml/features/correlation.py

Correlation-based feature removal.

Removes features that are highly correlated with a more important feature,
using SHAP importance as the ranking criterion.

Responsibilities:
    - Compute Pearson, Spearman and Kendall correlation matrices
    - Iterate features in SHAP importance order
    - Remove features that exceed the correlation threshold with a
      higher-ranked feature in ANY of the three methods
    - Optionally remove multicollinear features (variance inflation factor) that
      no single pairwise correlation reveals

What this module does NOT do:
    - SHAP computation          → features/shap_importance.py
    - Scaling                   → CV engine / PipelineStep
    - Pipeline orchestration    → features/selector.py
"""

from __future__ import annotations

from typing import Literal, Optional, cast

import numpy as np
import pandas as pd
from loguru import logger

CorrelationMethod = Literal["pearson", "spearman", "kendall"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def remove_correlated_features(
    X: pd.DataFrame,
    feature_importance: pd.Series,
    corr_threshold: float = 0.7,
    methods: Optional[list[CorrelationMethod]] = None,
) -> list[str]:
    """
    Return a list of selected (uncorrelated) features ranked by SHAP importance.

    Features are evaluated in descending SHAP importance order. A feature is
    removed if its absolute correlation with any already-selected higher-ranked
    feature exceeds corr_threshold in ANY of the specified methods.

    Args:
        X:                  DataFrame of features (unscaled — correlation is
                            computed on raw values).
        feature_importance: pd.Series indexed by feature name, sorted descending.
                            Typically the output of get_shap_values().
        corr_threshold:     Absolute correlation threshold (default 0.7).
        methods:            Correlation methods to apply. A feature is removed
                            if it exceeds the threshold in any one of them.

    Returns:
        List of selected feature names in importance order.

    Raises:
        ValueError: If corr_threshold is not in the half-open interval (0, 1].
    """
    if methods is None:
        methods = ["pearson", "spearman", "kendall"]
    if not 0 < corr_threshold <= 1:
        raise ValueError(f"corr_threshold must be in (0, 1], got {corr_threshold}")

    # Pearson/Spearman are cheap matrix ops, so precompute them in full. Kendall's
    # full matrix is O(p² n²) and dominates everything else, so compute it lazily
    # per pair (O(n log n) via scipy) — only for pairs that survive the cheaper
    # screens and are actually reached, with results cached.
    eager_methods: list[CorrelationMethod] = [m for m in methods if m != "kendall"]
    corr_matrices: dict[str, pd.DataFrame] = {method: X.corr(method=method) for method in eager_methods}
    use_kendall = "kendall" in methods

    kendall_cache: dict[tuple, float] = {}

    def _kendall_abs(a, b) -> float:
        key = (a, b) if a <= b else (b, a)
        val = kendall_cache.get(key)
        if val is None:
            from scipy.stats import kendalltau

            tau = kendalltau(X[a].to_numpy(), X[b].to_numpy())[0]
            val = abs(cast(float, tau))
            kendall_cache[key] = val
        return val

    selected_features: list[str] = []
    removed_features: set[str] = set()

    n_original = len(feature_importance)

    for feature in feature_importance.index:
        if feature in removed_features:
            continue

        selected_features.append(feature)

        # Check all remaining features against the current selected feature
        for other in X.columns:
            if other == feature or other in removed_features:
                continue

            # Remove if correlation exceeds threshold in any method. Cheap methods
            # are screened first; Kendall is only computed when they don't already
            # flag the pair.
            correlated = any(
                abs(cast(float, corr_matrices[method].loc[feature, other])) > corr_threshold for method in eager_methods
            )
            if not correlated and use_kendall:
                correlated = _kendall_abs(feature, other) > corr_threshold

            if correlated:
                removed_features.add(other)

    n_removed = n_original - len(selected_features)
    logger.info(
        f"Feature selection: {len(selected_features)}/{n_original} kept, "
        f"{n_removed} removed (threshold={corr_threshold})"
    )

    return selected_features


def variance_inflation_factors(X: pd.DataFrame) -> pd.Series:
    """
    Variance inflation factor of each column: 1 / (1 − R²) of regressing it (with an
    intercept) on all other columns. inf when a column is an exact linear combination
    of the others.

    Args:
        X: DataFrame of at least two features.

    Returns:
        pd.Series of VIF indexed by column name.
    """
    values = X.to_numpy(dtype=float)
    values = values - values.mean(axis=0)
    vifs = {}
    for j, name in enumerate(X.columns):
        target = values[:, j]
        others = np.delete(values, j, axis=1)
        coef, *_ = np.linalg.lstsq(others, target, rcond=None)
        ss_res = float(np.sum((target - others @ coef) ** 2))
        ss_tot = float(np.sum(target**2))
        vifs[name] = np.inf if ss_res <= 1e-12 * ss_tot else ss_tot / ss_res
    return pd.Series(vifs, dtype=float)


def remove_high_vif_features(
    X: pd.DataFrame,
    features: list[str],
    max_vif: float,
) -> list[str]:
    """
    Drop multicollinear features until every remaining VIF is at most max_vif.

    The pairwise filter (remove_correlated_features) cannot see a feature that is a
    linear combination of several retained ones while being only moderately correlated
    with each. Here, while any VIF exceeds max_vif, the lowest-ranked feature among
    those above it is dropped and VIFs are recomputed — so importance still decides
    which member of a collinear group survives. VIF is a linear (Pearson-type) measure.

    Args:
        X:        DataFrame holding at least the columns in features.
        features: Candidate features in descending importance order.
        max_vif:  Largest acceptable VIF (> 1; 5 and 10 are common choices).

    Returns:
        Retained features in the original importance order.

    Raises:
        ValueError: If max_vif <= 1.
    """
    if max_vif <= 1:
        raise ValueError(f"max_vif must be > 1, got {max_vif}")
    kept = list(features)
    dropped: list[str] = []
    while len(kept) > 1:
        vif = variance_inflation_factors(X[kept])
        above = [f for f in kept if vif[f] > max_vif]
        if not above:
            break
        worst = above[-1]  # lowest importance among the multicollinear features
        kept.remove(worst)
        dropped.append(worst)
    if dropped:
        logger.info(f"VIF filter (max_vif={max_vif}): removed {len(dropped)} multicollinear feature(s): {dropped}")
    return kept


def remove_low_importance_features(
    features: list[str],
    feature_importance: pd.Series,
    min_share: float,
) -> list[str]:
    """
    Drop features contributing less than min_share of the retained features' importance.

    Shares are renormalised over `features` (the set left after the correlation and VIF
    filters), so a dropped correlated partner no longer counts toward the total. The cut
    is a single pass — shares are not recomputed after removal, which would cascade.
    Relative shares make the threshold independent of the SHAP output scale (log-odds,
    probability, transformed target).

    Args:
        features:           Candidate features in descending importance order.
        feature_importance: Mean |SHAP| per feature (must cover every candidate).
        min_share:          Smallest acceptable share of total importance, in (0, 1).

    Returns:
        Retained features in the original order. All are kept when total importance is 0.

    Raises:
        ValueError: If min_share is not in (0, 1).
    """
    if not 0 < min_share < 1:
        raise ValueError(f"min_importance_share must be in (0, 1), got {min_share}")
    importance = feature_importance.reindex(features).abs()
    total = float(importance.sum())
    if total <= 0:
        return list(features)
    share = importance / total
    kept = [f for f in features if share[f] >= min_share]
    dropped = [f for f in features if f not in kept]
    if dropped:
        logger.info(
            f"Importance filter (min_importance_share={min_share}): removed {len(dropped)} "
            f"low-contribution feature(s): {dropped}"
        )
    return kept
