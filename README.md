# H2ML

![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![PyPI](https://img.shields.io/pypi/v/h2ml)](https://pypi.org/project/h2ml/)
[![Docs](https://img.shields.io/badge/docs-h2ugoparra.github.io%2Fh2ml-blue)](https://h2ugoparra.github.io/h2ml/)

Models trained on spatial data often look better than they are, because nearby points end up in both training and test sets (spatial leakage). H2ML is an AutoML pipeline that can hold out whole areas and years, and map where its predictions can be trusted.

It was built for spatial and spatio-temporal modelling, such as species distribution models, and wraps sklearn-compatible estimators in four steps. In one call it screens all registered models, reduces features via SHAP importance and correlation filtering, and tunes the winner with Optuna.

Validation is built for data with coordinates and dates: spatial and space-time cross-validation, spatial holdouts, area-of-applicability masks (Meyer & Pebesma) and prediction maps. Without coordinates it runs as a general tabular AutoML pipeline.

## Installation

```bash
uv add h2ml
# or
pip install h2ml
```

For boosting libraries (LightGBM, XGBoost, CatBoost):

```bash
uv add h2ml[boosting]
# or
pip install h2ml[boosting]
```

A runnable example using public sklearn datasets is in [`examples/quickstart.ipynb`](examples/quickstart.ipynb).

## Quick start

```python
import numpy as np
from h2ml import H2MLPipeline, PipelineConfig, PipelineData

# Build the data container
store = PipelineData(
    X=X_arr,
    feature_names=feature_cols,
    y=y_arr,
)

# Configure and run
pipeline = H2MLPipeline(config=PipelineConfig(
    task_type="classification",   # or "regression"; the TaskType enum is also accepted
    metric="AUC",
    n_splits=5,
    n_trials=50,
    verbose=True,
))
result = pipeline.run(store)

# Inspect results
print(result.summary())
print(result.best_model_name, result.best_stage)
```

### Regression with y-transform sweep

```python
config = PipelineConfig(
    task_type="regression",
    metric="R2",
    verbose=True,
)
pipeline = H2MLPipeline(config=config)
result = pipeline.run(store, transforms=["log", "sqrt", "count", "wincount"])
```

Available transform names: `"count"` (identity), `"log"`, `"sqrt"`, `"wincount"`, `"winlog"`, `"winsqrt"`. Winsorize-based transforms cap `y` at the 99th percentile of its non-zero values, and are skipped silently when nothing lies above that cap.

### Partial runs

The methods that start at step 1 accept an optional `transforms` list (same as `pipeline.run()`); the resume methods take an optional `transform_stores` and otherwise rebuild the winning transform's store from `result.features`.

```python
# Screen models only (step 1)
result = pipeline.run_step1_only(store)

# Steps 1–2: run feature selection, then inspect before continuing
result = pipeline.run_step1_to_step2(store)
print(result.selector.importance_summary())
print(result.features_reduced.feature_names)

# Steps 1–3: full model and stage selection without HPO
result = pipeline.run_step1_to_step3(store)

# Resume from step 3 using a result that already has features_reduced.
result = pipeline.run_from_step3(result)

# Re-run HPO only on a previously saved result (skips steps 1–3).
# Requires: features, features_reduced, selector, best_model_name,
#           best_stage, best_model_value.
result = PipelineResult.load("runs/experiment_01")
result = pipeline.run_step4_only(result)
```

## The 4-step pipeline

| Step | What happens | Key output on `PipelineResult` |
|------|-------------|-------------------------------|
| 1 | K-fold CV all models (× optional y-transforms) on all features | `best_model_name`, `step1_agg_df` |
| 2 | Fit best model → SHAP importance → correlation-based feature drop | `features_reduced`, `selector` |
| 3 | K-fold CV all models on reduced features (winning transform only); compare vs step 1 (optionally preferring reduced on ties — `prefer_reduced_on_tie`) | `best_stage` (`"default"` or `"reduced"`), `best_feature_stage` |
| 4 | Optuna HPO on the winning (model, stage, transform) | `best_params`, `step4_agg_df` |

Step 4 is skipped when the winning model has `opt_enabled=False` in the registry (e.g. LogisticRegression, GaussianNB, KNeighborsClassifier).

## `PipelineConfig` reference

| Parameter | Default | Description |
|-----------|---------|-------------|
| `task_type` | `"classification"` | `"classification"` or `"regression"` (case-insensitive); a `TaskType` member is also accepted |
| `metric` | `"AUC"` | Short metric name for model selection and HPO. Minimisation direction is derived automatically. Classification: `"AUC"`, `"AUCPR"`, `"F1"`, `"LogLoss"`, `"Brier"`. Regression: `"R2"`, `"MAE"`, `"RMSE"`, `"PoissonDev"` (non-negative counts or rates). `"AUC_PR"` is a deprecated alias for `"AUCPR"`. |
| `n_splits` | `5` | Folds for steps 1 and 3 |
| `n_jobs` | `-1` | Parallel workers for CV in steps 1 and 3; must be non-zero |
| `opt_n_splits` | `3` | Folds used inside Optuna (fewer = faster) |
| `corr_threshold` | `0.7` | Correlation threshold for dropping features in step 2. A feature is dropped if it exceeds this value in any of Pearson, Spearman, or Kendall correlation with a higher-ranked feature. |
| `n_trials` | `50` | Optuna trials in step 4 |
| `n_hpo_repeats` | `1` | Independent HPO runs with different fold seeds; best is kept. `n_trials` is split across them |
| `min_features` | `1` | Minimum features retained after the correlation filter |
| `handle_imbalance` | `False` | Inject `class_weight="balanced"` for supporting classifiers; `"auto"` only when the minority-class ratio is below 0.1 |
| `max_vif` | `None` | Step 2: after the correlation filter, drop features whose variance inflation factor exceeds this value; `None` skips |
| `min_importance_share` | `None` | Step 2: after the correlation and VIF filters, drop features whose share of total mean \|SHAP\| is below this value (e.g. `0.01` = 1%); `None` skips |
| `prefer_reduced_on_tie` | `False` | Step 3: select a reduced-feature candidate over an all-features winner when the two are statistically tied on paired folds (1-SE rule) |
| `select_features_in_folds` | `False` | Step 3: re-run feature selection on each fold's training rows, so the default-vs-reduced comparison is unbiased (about `n_splits`× the step-2 cost) |
| `selection_scoring` | `"pooled"` | Regression selection in steps 1, 3 and 4: one score over all out-of-fold rows. `"fold_mean"` uses the mean of fold scores with a fold-spread penalty. Classification always uses the fold mean |
| `mean_correction` | `None` | `"ratio"`: the final model rescales `log`/`sqrt`-family predictions so their total matches the observed out-of-fold total. CV scores and selection stay uncorrected |
| `holdout_frac` | `0.0` | Fraction of rows set aside before step 1 and scored once on the final configuration |
| `holdout_strategy` | `"auto"` | `"auto"` (`"time"` with `cv_groups`, else whole spatial blocks with coords, else random), `"random"` or `"time"` (latest rows by `store.times`; whole years with `cv_groups`) |
| `holdout_refit` | `"dev"` | Rows the final model fits on with a holdout: `"dev"` or `"all"` |
| `holdout_min_minority` | `None` | Drop the holdout when it would hold fewer rows than this of any class (classification) or of non-zero rows (regression) |
| `time_bin_resolution` | `"month"` | Time bins for local conformal cells: `"month"` or `"season"` |
| `random_state` | `42` | Global seed |
| `verbose` | `False` | Log step-by-step progress to stdout |

See the [full reference](https://h2ugoparra.github.io/h2ml/configuration/) for details.

### Spatial CV parameters

Set `store.coords` to an `(n_samples, 2)` array of spatial coordinates to activate spatial cross-validation. All parameters below are ignored when `coords` is `None`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spatial_cv_method` | `"spcv"` | `"block"` (quantile-grid) or `"spcv"` (AHC + cluster ensemble) |
| `spatial_cv_metric` | `"euclidean"` | `"euclidean"` or `"haversine"` (expects lat/lon in degrees) |
| `n_blocks_per_fold` | `5` | Blocks per test fold for the block splitter |
| `ahc_threshold` | `None` | AHC distance threshold for `spcv`; auto-set to 10th percentile of pairwise distances when `None` |
| `exact_max_samples` | `5000` | n ≤ this → exact scipy AHC; n > → approximate sklearn AHC with k-NN graph |
| `knn_neighbors` | `15` | k for the k-NN connectivity graph in approximate AHC |
| `pca_components` | `0.95` | Variance retained by PCA on block covariates in `spcv` stage 2 |
| `spcv_use_target` | `True` | Include the target view in `spcv` fold assignment; holdouts and `nested_cv` outer folds never use it |

### Year-grouped and space-time CV

Set `store.times` and `cv_groups="year"` to hold out whole years (for models that predict future years); these take precedence over spatial blocks.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cv_groups` | `None` | `"year"`: each fold holds out a group of consecutive years (`n_splits` groups) |
| `year_start_month` | `1` | Month a year starts in, e.g. `7` for July–June years |
| `year_gap` | `0` | Years either side of a test group left out of training |
| `space_time` | `False` | With `store.coords`: test one spatial fold in one year group, train without both (up to `n_splits²` folds) |

## Supported models

**Classifiers** — LogisticRegression, GaussianNB, KNeighborsClassifier, RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier, SVC, ExtraTreesClassifier, BaggingClassifier, AdaBoostClassifier, LGBMClassifier\*, CatBoostClassifier\*, XGBClassifier\*

**Regressors** — PoissonRegressor, KNeighborsRegressor, RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, SVR, ExtraTreesRegressor, BaggingRegressor, AdaBoostRegressor, LGBMRegressor\*, CatBoostRegressor\*, XGBRegressor\*

\* Registered only when the package is installed. Custom models can be injected by passing a `models` list directly to `H2MLPipeline`; see [Custom Models and Search Spaces](https://h2ugoparra.github.io/h2ml/guides/models/).

## `PipelineResult`

```python
result.summary()                  # combined agg DataFrame across all completed stages
result.summary("AUC_Test_Mean")   # sorted by metric; "_Test_Mean" = mean of per-fold held-out scores
                                  # (regression also has "_Test_Pooled", the score selection uses)
result.completed_steps            # e.g. [1, 2, 3, 4]
result.best_model_name            # winning model
result.best_stage                 # "default" | "reduced" | "optimized"
result.best_feature_stage         # "default" | "reduced" — feature store used by build_final_model()
result.y_transform                # winning y-transform (regression only)
result.cv_type                    # "spatial" | "random" | "year" | "space_time" — from store.coords / cv_groups
result.cv_warnings                # failed folds and [metric], [ranking], [selection], [transform], [skill], [holdout] flags
result.ranking_robustness()       # paired-fold ties and per-metric ranks of the selection
result.oof_skill()                # classification: pooled OOF Brier and Brier skill over prevalence
result.fold_summary()             # rows / rarer-class (or non-zero) rows per fold, and the space-time cell each holds out
result.step1_agg_df               # per-model mean/std metrics from step 1
result.features_reduced           # PipelineData after feature selection
result.selector.importance_summary()  # SHAP importances as a DataFrame
result.oof_predictions            # assembled OOF predictions of the selected configuration
result.oof_labels                 # true labels paired with oof_predictions
result.best_cv_result             # CVResult for the final winning model
```

> **Note:** `result.splitter` is saved with the result. Results saved by h2ml 0.4.1 or earlier load with `result.splitter = None`.

### Exporting the final model

```python
from h2ml.pipeline.final_model import FinalModel

final = result.build_final_model()   # fits on full training set
final.predict(X_new)
final.predict_proba(X_new)           # classification only

final.save("models/final.pkl")
final = FinalModel.load("models/final.pkl")
```

`FinalModel.predict()` accepts a DataFrame (columns aligned by name) or a numpy array (must match `feature_names` order).

### Conformal prediction intervals

`build_final_model()` automatically calibrates a conformal predictor from the out-of-fold CV predictions — no held-out data required. With `holdout_frac > 0` it uses the holdout residuals instead.

```python
final = result.build_final_model()

# Regression — 90% prediction interval for each sample
lower, upper = final.predict_interval(X_new, alpha=0.10)

# Classification — prediction set for each sample
sets = final.predict_set(X_new, alpha=0.10)
# sets[i] == [1]    → confident prediction of class 1
# sets[i] == [0]    → confident prediction of class 0
# sets[i] == [0, 1] → uncertain; true label could be either
```

Both methods work on any input — held-out test samples, a prediction grid, spatial rasters, etc. The `alpha` parameter controls the miscoverage level: `alpha=0.10` targets ≥ 90% coverage.

**How it works:** nonconformity scores (`|y − ŷ|` for regression, `1 − p(true class)` for classification) are computed from the OOF folds (or the holdout) and a threshold `q` is stored. At inference time the interval is `ŷ ± q` (regression) or the set of classes with score ≤ `q` (classification).

**Limitations:**

- By default intervals are **constant-width** — the same `q` is added to every prediction. With `store.coords` (and optionally `store.times`), passing `coords=`/`times=` to `predict_interval` uses per-block thresholds instead; see [spatio-temporal local calibration](https://h2ugoparra.github.io/h2ml/guides/conformal/#spatio-temporal-local-calibration).
- Coverage is **marginal**, not conditional: the guarantee holds on average over new draws from the training distribution. Predictions on out-of-distribution inputs (e.g. spatial extrapolation beyond the training extent) may not achieve nominal coverage.
- If `result.y_transform` is set, `predict()` and `predict_interval()` both return the **original scale** — don't apply the inverse transform to their output. Intervals stay symmetric, so they can't follow the skew of a log or sqrt target.

### Delta model (presence/abundance)

`DeltaFinalModel` combines a presence/absence classifier and a count/abundance regressor into a single model:

```
ŷ = P(present) × E(count | present)
```

The regressor's y-transform is inverted automatically inside `predict()`, so the output is always in the original count scale.

```python
from h2ml.pipeline.final_model import build_delta_final_model, DeltaFinalModel

# clf_result: PipelineResult from a binary classifier trained on all N samples
# reg_result: PipelineResult from a regressor trained on positive-only samples
positive_idx = np.where(y_all > 0)[0]
X_df = pd.DataFrame(X_all, columns=feature_names)

delta = build_delta_final_model(clf_result, reg_result, X_df, y_all, positive_idx)
delta.predict(X_new)                                 # delta predictions
lower, upper = delta.predict_interval(X_new, alpha=0.10)  # conformal interval

delta.save("models/sparrow_delta-model")
delta = DeltaFinalModel.load("models/sparrow_delta-model")
```

Pass a DataFrame when the classifier and regressor use different feature sets — each sub-model selects its own columns by name. Pass a numpy array only when both share the same feature order.

The conformal interval is calibrated on the combined OOF delta output (not each component separately) and the lower bound is clipped at zero.

## Persistence

```python
from h2ml import PipelineResult

result.save("runs/experiment_01")
result = PipelineResult.load("runs/experiment_01")
```

DataFrames are serialised as Parquet, numpy arrays as `.npy`, and Python objects (selector, CV results) as joblib pickles under a single directory.

## Comparing runs

```python
from h2ml.evaluation.compare import compare_results

r1 = pipeline_a.run(store)
r2 = pipeline_b.run(store)

df = compare_results([r1, r2], labels=["baseline", "spatial_cv"], metric="AUC")
```

Returns a DataFrame with one row per result: `Run`, `Metric`, `Best_Model`, `Best_Stage`, `Y_Transform`, `Score_Mean`, `Score_Std`, `Conservative_Bound` (variance-penalised score), `Brier_Mean`, `OOF_Brier`, `N_Features`, `Completed_Steps`.

Pass `n_folds` to override automatic fold-count inference — useful when comparing results loaded from disk whose fold DataFrames may be absent.

## Visualization

```python
from h2ml.plots.plots import (
    pipeline_scores,    # model scores across the default, reduced and optimized stages
    cv_diagnostics,     # classification or regression diagnostic panel (takes a CVResult)
    shap_importance,    # horizontal bar chart of SHAP feature importances
    shap_summary_plot,  # SHAP beeswarm for the final best model
    shap_dependence,    # scatter + lowess for top-N features
)

pipeline_scores(result, save_path="plots/scores.png")
shap_importance(result.selector, save_path="plots/shap.png")
```

All functions accept an optional `save_path`; omit it to call `plt.show()` instead.

## Spatial inference (h2mare integration)

`h2ml.geo.geo_predict` provides functions for spatial-temporal prediction on gridded data via the `h2mare` package, which is a core dependency — no extra is required.

```python
from h2ml.geo.geo_predict import predict_map

predict_map(
    model=final,
    indexer=indexer,         # h2mare.ParquetIndexer
    dates=("2020-01", "2020-12"),
    bbox=(lon_min, lat_min, lon_max, lat_max),
    target_col="pm25",
    agg_by="month",
    save_path="maps/pm25_2020.png",
)
```

## RunMetadata

Attach experiment labels to results for multi-run comparison:

```python
from h2ml.evaluation.metrics import RunMetadata

pipeline = H2MLPipeline(
    config=config,
    metadata=RunMetadata(schema="v2_features", target="pm25", batch="2024-01"),
)
```

Labels appear as columns in all fold and agg DataFrames, making it easy to concatenate results across runs.

## Contributing

Contributions are welcome. To set up a development environment:

```bash
git clone https://github.com/h2ugoparra/h2ml
cd h2ml
uv sync --group dev
uv run pytest
```

Please submit issues or pull requests on [GitHub](https://github.com/h2ugoparra/h2ml).

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

This project was developed under the framework of [COSTA project](https://costaproject.org/en/) and [Marine Beacon](https://marinebeacon.eu/).
