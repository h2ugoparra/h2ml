"""
h2ml/evaluation/ranking.py

Robustness of a CV model selection, computed from per-fold metrics after select_best():
    - Paired fold comparison: every candidate is scored on the same folds, so the
      per-fold difference to the winner cancels fold difficulty (large under spatial
      CV) that the reported ± std includes. Its standard error uses the Nadeau–Bengio
      correction for overlapping training sets.
    - Cross-metric ranks: where each candidate ranks under every other metric.

Nothing here changes which model is selected. The pipeline acts on the
Indistinguishable flag only when PipelineConfig.prefer_reduced_on_tie is set (step 3).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from h2ml.evaluation.metrics import (
    METRIC_COL,
    METRIC_MINIMIZE,
    aggregate_metrics,
    select_best,
    selection_col,
    selection_score,
)

# Columns identifying one selection candidate in a fold DataFrame.
KEY_COLS = ("Model", "Y_transform", "Stage")

# Metric from a different family than the selection metric, and what the pair contrasts.
# Disagreement within a family (AUC vs AUCPR, Brier vs LogLoss) is mostly noise, and R2
# and RMSE rank identically on shared folds, so only one counterpart per metric is checked.
COUNTERPART_METRIC: dict[str, tuple[str, str]] = {
    "AUC": ("Brier", "ranking vs calibration"),
    "AUCPR": ("Brier", "ranking vs calibration"),
    "LogLoss": ("AUC", "calibration vs ranking"),
    "Brier": ("AUC", "calibration vs ranking"),
    "F1": ("AUC", "thresholded decisions vs ranking"),
    "R2": ("MAE", "conditional mean vs median"),
    "RMSE": ("MAE", "conditional mean vs median"),
    "PoissonDev": ("MAE", "conditional mean vs median"),
    "MAE": ("RMSE", "conditional median vs mean"),
}


def ranking_robustness(
    fold_df: pd.DataFrame,
    metric: str,
    n_folds: Optional[int] = None,
    selection_scoring: str = "fold_mean",
    test_train_ratio: Optional[float] = None,
) -> pd.DataFrame:
    """
    Paired-fold and cross-metric robustness of the selection made on fold_df.

    The winner is re-derived with select_best() exactly as the pipeline selects it
    (the pooled score, or the confidence-bound score with the fold-centred std). Each
    other candidate is compared with it on the folds both completed (a NaN score, e.g.
    AUC on a single-class fold, drops that fold from that pair only). A pooled winner
    can lag on the unweighted paired folds, so Winner_Gap may be negative.

    Args:
        fold_df: Per-fold metrics (step1_fold_df, or step 1 + step 3 concatenated).
        metric:  Short selection metric name, e.g. "AUC" or "RMSE".
        n_folds: CV folds behind fold_df; inferred from the "Fold" column when None.
        selection_scoring: The rule the selection used, as in PipelineConfig.
        test_train_ratio: Mean test over training fold size in the Nadeau–Bengio
                 correction (see fold_size_ratio). None uses 1/(k-1), exact for k-fold CV
                 that trains on every row outside the test fold.

    Returns:
        One row per candidate (key columns Model/Y_transform/Stage as present), sorted
        by rank under metric, with columns:
            <metric>_Test_Mean — mean held-out score
            Winner_Gap         — mean paired difference, oriented so positive = winner better
            Gap_SE             — Nadeau–Bengio corrected SE of Winner_Gap
            Folds_Won          — folds where the winner scored strictly better
            Paired_Folds       — folds both completed
            Indistinguishable  — Winner_Gap ≤ Gap_SE (a heuristic tie, not a formal test)
            Is_Winner          — the select_best winner, i.e. before any
                                 prefer_reduced_on_tie switch in the pipeline
            Is_Flat            — no prediction spread in any fold; only selectable
                                 when every candidate is flat
            Rank_<m>           — rank (1 = best) under each metric present, by the same
                                 score select_best uses
    """
    n_folds = n_folds or int(fold_df["Fold"].nunique())
    keys = [c for c in KEY_COLS if c in fold_df.columns]
    agg = aggregate_metrics(fold_df)
    if "Is_Flat" not in agg.columns:  # fold tables saved without the flag
        agg["Is_Flat"] = False
    col = selection_col(metric, selection_scoring)
    if col not in agg.columns:  # fold tables saved without pooled inputs
        col = METRIC_COL[metric]
    best = select_best(agg, col, METRIC_MINIMIZE[metric], n_folds, fold_df)
    winner = tuple(best["row"][k] for k in keys)

    test_col = f"{metric}_Test"
    sign = -1.0 if METRIC_MINIMIZE[metric] else 1.0
    scores = {key: g.set_index("Fold")[test_col] for key, g in fold_df.groupby(keys, dropna=False)}
    winner_scores = scores[winner]

    rows = []
    for key, s in scores.items():
        is_winner = key == winner
        d = (sign * (winner_scores - s)).dropna()  # aligned on Fold
        k = len(d)
        gap = float(d.mean()) if k else np.nan
        ratio = test_train_ratio if test_train_ratio is not None else 1 / max(k - 1, 1)
        se = float(np.sqrt(d.var(ddof=1) * (1 / k + ratio))) if k >= 2 and not is_winner else np.nan
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "Winner_Gap": gap,
                "Gap_SE": se,
                "Folds_Won": int((d > 0).sum()),
                "Paired_Folds": k,
                "Indistinguishable": bool(gap <= se) if not np.isnan(se) else False,
                "Is_Winner": is_winner,
            }
        )
    paired = pd.DataFrame(rows)

    rank_cols = []
    for m, mean_col in METRIC_COL.items():
        if mean_col in agg.columns:
            rank_col = selection_col(m, selection_scoring)
            rank_col = rank_col if rank_col in agg.columns else mean_col
            score = selection_score(agg, rank_col, METRIC_MINIMIZE[m], n_folds, fold_df)
            agg[f"Rank_{m}"] = score.rank(ascending=METRIC_MINIMIZE[m], method="min")
            rank_cols.append(f"Rank_{m}")

    out = agg[keys + [METRIC_COL[metric], "Is_Flat"] + rank_cols].merge(paired, on=keys)
    out = out[keys + [METRIC_COL[metric]] + list(paired.columns[len(keys) :]) + ["Is_Flat"] + rank_cols]
    return out.sort_values(f"Rank_{metric}").reset_index(drop=True)


def fold_size_ratio(splitter, n_samples: int) -> float:
    """
    Mean test-fold size over mean training-fold size of a splitter's folds on n_samples
    rows. The splitter must not need X or y to split (year-grouped and spatial do).
    """
    sizes = np.array([(te.size, tr.size) for tr, te in splitter.split(np.empty((n_samples, 0)))])
    return float(sizes[:, 0].mean() / sizes[:, 1].mean())


def flat_warnings(
    agg_df: pd.DataFrame,
    metric: str,
    selection_scoring: str,
    n_folds: int,
    fold_df: pd.DataFrame,
) -> list[str]:
    """[selection] warnings about candidates whose predictions don't vary."""
    if "Is_Flat" not in agg_df.columns:
        return []
    is_flat = agg_df["Is_Flat"].eq(True)  # NaN on rows from results saved without the flag
    if not is_flat.any():
        return []
    if is_flat.all():
        return [
            "[selection] Every candidate predicts a constant value, so the CV shows no usable signal "
            "for this target. The best one was kept and step 2 keeps every feature."
        ]
    keys = [c for c in KEY_COLS if c in agg_df.columns and (c == "Model" or agg_df[c].nunique() > 1)]
    names = [" | ".join(str(r[k]) for k in keys if pd.notna(r[k])) for _, r in agg_df[is_flat].iterrows()]
    msg = f"[selection] Excluded {len(names)} constant-prediction candidate(s): {', '.join(names)}."
    col = selection_col(metric, selection_scoring)
    unguarded = select_best(agg_df.drop(columns="Is_Flat"), col, METRIC_MINIMIZE[metric], n_folds, fold_df)
    if is_flat[unguarded["row"].name]:
        msg += f" One of them would have won on {metric}, which suggests weak signal for this target."
    return [msg]


def ranking_warnings(robust_df: pd.DataFrame, metric: str) -> list[str]:
    """
    Turn a ranking_robustness() table into at most two warnings:
        - candidates indistinguishable from the winner on paired folds
        - the winner ranking below 1st on the counterpart-family metric
    """
    if len(robust_df) < 2:
        return []
    # Label by the key columns that actually vary (Stage is constant within step 1).
    keys = [c for c in KEY_COLS if c in robust_df.columns and (c == "Model" or robust_df[c].nunique() > 1)]

    def label(row: pd.Series) -> str:
        return " | ".join(str(row[k]) for k in keys if pd.notna(row[k]))

    winner = robust_df.loc[robust_df["Is_Winner"]].iloc[0]
    msgs = []

    ties = robust_df.loc[robust_df["Indistinguishable"]]
    if not ties.empty:
        names = ", ".join(label(r) for _, r in ties.iterrows())
        msgs.append(
            f"{metric}: {len(ties)} candidate(s) within one corrected SE of the winner {label(winner)} "
            f"on paired folds ({names}). The CV data does not separate them."
        )

    cp, contrast = COUNTERPART_METRIC[metric]
    rank_col = f"Rank_{cp}"
    if rank_col in robust_df.columns and pd.notna(winner[rank_col]) and winner[rank_col] > 1:
        top = robust_df.loc[robust_df[rank_col] == 1].iloc[0]
        msgs.append(
            f"{metric} winner {label(winner)} ranks {int(winner[rank_col])}/{len(robust_df)} on {cp} "
            f"(best on {cp}: {label(top)}). The two metrics contrast {contrast} — "
            "a trade-off to weigh, not a reason to switch metric."
        )
    return msgs
