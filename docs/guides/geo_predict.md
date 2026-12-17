# Geo Prediction

> **Prerequisites:** The functions in this module read features directly from a hive-partitioned parquet store. The feature data for all requested targets, years, and spatial tiles must be present in the store before calling any prediction function — missing partitions will produce no rows for those combinations rather than raising an error.

The `h2ml.geo` module bridges trained `FinalModel`s and hive-partitioned parquet feature stores (via `h2mare.ParquetIndexer`) to generate spatial predictions at scale.

No extra install is required — `h2mare` is a core dependency and brings in `cartopy` and `polars`:

```bash
uv add h2ml
# or
pip install h2ml
```

## predict_for_year

Generate predictions for a full calendar year across one or more targets.

```python
from pathlib import Path
from h2ml.geo.geo_predict import predict_for_year

df = predict_for_year(
    target=["sparrow", "finch"],
    year=2023,
    root_dir=Path("project/"),
    input_parquet_dir=Path("data/features/"),
    schema="v1",
    geo_extent=(-10.0, 35.0, 30.0, 70.0),  # xmin, ymin, xmax, ymax
)
```

Models are loaded from `root_dir/models/{target}_{schema}_final-model.pkl`. Targets whose model file is missing or whose prediction raises an exception are skipped with a warning — the rest still complete.

Output columns: `['index', 'time', 'lon', 'lat', '{target}_{schema}', ...]`

Rows with any null feature value appear as `null` in the prediction columns, preserving alignment with the original spatial grid.

### Conformal interval columns

Pass `alpha` to add conformal bound columns for calibrated models. Uncalibrated models and multiclass classifiers always return point predictions only.

```python
df = predict_for_year(
    target="sparrow",
    year=2023,
    root_dir=Path("project/"),
    input_parquet_dir=Path("data/features/"),
    schema="v1",
    geo_extent=(-10.0, 35.0, 30.0, 70.0),
    alpha=0.10,  # 90% coverage
)
# columns: sparrow_v1, sparrow_v1_pi_lower, sparrow_v1_pi_upper
```

### Spatio-temporal varying intervals

When the model has a `LocalConformalCalibration` (built when `store.coords` and/or `store.times` were provided during training), passing `local=True` makes `predict_for_year` extract `lon`, `lat`, and `time` from the scan and produce interval widths that vary by location and season.

!!! warning "Coordinate order"
    `local=True` passes coordinates as `(lat, lon)`, so the model must have been trained with `store.coords` in that order. With `(lon, lat)` the intervals use the wrong spatial block's width, and no error is raised.

`local` defaults to `False`, so intervals use the global constant-width threshold unless you opt in:

```python
# Global constant-width intervals (default)
df_global = predict_for_year(..., alpha=0.10)

# Spatio-temporally varying widths (requires a LocalConformalCalibration)
df_local = predict_for_year(..., alpha=0.10, local=True)
```

See [Conformal Prediction — Spatio-temporal local calibration](conformal.md#spatio-temporal-local-calibration) for details on how the local calibration is built and tuned.

The meaning of the bound columns differs by task type:

**Regression** — per-sample outcome bounds in the original (inverse-transformed) count scale. They are symmetric around the prediction, with or without a y-transform, apart from the clip at zero:

```
pi_lower = max(0, ŷ − q)
pi_upper = ŷ + q
```

where `q` is a per-sample threshold when `local=True`, or the global quantile when `local=False`.

**Binary classification** — per-sample calibration bands in probability space:

```
pi_lower = clip(p − q, 0, 1)
pi_upper = clip(p + q, 0, 1)
```

!!! note
    Unlike regression, these bounds are not a formal coverage guarantee on the class label — they are a calibration band expressing how much the predicted probability could plausibly shift given past model errors.

### Area of applicability columns

A model can only be trusted where the feature combinations resemble its training
data. Mapping into new regions, years or conditions can produce confident-looking
predictions — and conformal intervals — in feature space the model never saw.
`aoa=True` adds two columns per target (Meyer & Pebesma 2021):

```python
df = predict_for_year(..., aoa=True)
# columns: sparrow_v1, sparrow_v1_di, sparrow_v1_aoa
```

- `{target}_{schema}_di`: the **dissimilarity index**. It is the distance to the nearest
  training row in standardised feature space, with features weighted by their step-2
  SHAP importance, divided by the mean distance between training rows. 0 means the row
  matches a training row.
- `{target}_{schema}_aoa`: `True` when DI is at or below the model's threshold. The
  threshold is the upper boxplot whisker of the training rows' own DI, each measured
  against the rows outside its CV fold, so it reflects how far CV already had to
  extrapolate. With spatial CV the threshold comes from spatial folds.

Rows outside the AOA (`_aoa == False`) are extrapolations: the CV score and the
conformal coverage do not describe them. Mask or flag them rather than reading them
as predictions. The same check is available directly on the model:

```python
di, inside = final.area_of_applicability(X_new)   # DataFrame (aligned by name) or ndarray
final.applicability.threshold                     # DI cut-off
final.applicability.train_di                      # cross-validated DI of the training rows
```

`build_final_model()` fits the AOA on the rows the CV ran on (the dev rows when a
holdout is used). FinalModels saved before this feature have no AOA. `aoa=True` then
logs a warning and writes no AOA columns; rebuild the model with
`result.build_final_model()`. `predict_for_year_delta(..., aoa=True)` adds a single
`{target}_{schema}_aoa` column, `True` only where the row is inside both sub-models' AOA.

## predict_for_year_delta

Same as `predict_for_year` but loads `DeltaFinalModel`s (two-component presence × abundance models). Model directories are expected at `root_dir/models/{target}_{schema}_final-model/`.

Unlike `predict_for_year` where `alpha` defaults to `None` (point predictions only), here `alpha` defaults to `0.10` — intervals are always attempted and omitted only when the model has no `ConformalCalibration`.

```python
from h2ml.geo.geo_predict import predict_for_year_delta

df = predict_for_year_delta(
    target=["sparrow", "finch"],
    year=2023,
    root_dir=Path("project/"),
    input_parquet_dir=Path("data/features/"),
    schema="v1",
    geo_extent=(-10.0, 35.0, 30.0, 70.0),
    alpha=0.10,
    local=True,   # opt in to LocalConformalCalibration; default is False (global threshold)
)
# columns per target: {target}_{schema}, {target}_{schema}_pi_lower, {target}_{schema}_pi_upper
```

The delta prediction is `P(present) × E(count | present)`. The conformal intervals are calibrated on the full combined delta output (not per component) and are always in the original count scale. Targets without a saved `ConformalCalibration` produce point predictions only.

## predict_map

Quickly visualise model predictions aggregated over a spatial-temporal grid without saving results to disk. Useful for exploratory inspection of a single model.

```python
from h2mare.storage import ParquetIndexer
from h2ml.geo.geo_predict import predict_map

indexer = ParquetIndexer(Path("data/features/"))

predict_map(
    model=final,                          # FinalModel
    indexer=indexer,
    dates=("2023-01-01", "2023-12-31"),
    bbox=(-10.0, 35.0, 30.0, 70.0),      # xmin, ymin, xmax, ymax
    target_col="sparrow_v1",
    agg_by="month",                       # "month" or "season"
)
```

The map shows exactly `bbox`, even where its edges have no data.

Set `save_path` to write the figure to disk instead of calling `plt.show()`:

```python
predict_map(..., save_path="figures/sparrow_2023.png")
```

`vminmax` clips the colormap to a fixed range, useful when comparing maps across years:

```python
predict_map(..., vminmax=(0.0, 50.0))
```

`mask_outside_aoa=True` drops cells outside the model's
[area of applicability](#area-of-applicability-columns) before aggregating, so the map
only shows where the model can be trusted:

```python
predict_map(..., mask_outside_aoa=True)
```

A cell whose rows are all outside the area of applicability in a month or season is drawn
grey, with an "Outside the area of applicability" legend entry. Cells with missing features
stay blank, and the sea is left unpainted so they don't pass for open ocean. A cell with
some rows inside shows the mean over those rows.

### Differences from `predict_for_year`

| | `predict_for_year` | `predict_map` |
|---|---|---|
| Output | Polars DataFrame | Plot only (`None`) |
| Targets | Multiple | Single model |
| Conformal intervals | Yes (with `alpha`) | No |
| Area of applicability | `_di` / `_aoa` columns (with `aoa`) | Masking (with `mask_outside_aoa`) |
| Temporal aggregation | None (raw time column) | `"month"` or `"season"` |
| Typical use | Production pipeline | Exploratory / QA |
