# Changelog

All notable changes to this project will be documented in this file.

## [0.7.0] - 2026-12-22

### Added

- Saved models and results record the package versions that wrote them: h2ml, Python,
  scikit-learn, numpy, polars, pandas, and the boosting libraries when installed. They are
  in `metadata.json` for `PipelineResult`, `versions.json` for `DeltaFinalModel`, and
  `<file>.versions.json` beside a `FinalModel` pickle, and loaded objects expose them as
  `.versions`. Loading with a different h2ml or scikit-learn logs one warning, before
  unpickling, so a failure that follows comes with its likely cause. Each mismatch warns
  once per session. Saves from earlier versions have no record and load as before.

### Changed

- The SVC candidate is now `h2ml.core.calibrated_svc.CalibratedSVC` instead of
  `SVC(probability=True)`, which scikit-learn 1.11 removes. It takes SVC's own parameters
  (search spaces, `class_weight` and saved `best_params` are unchanged) and builds
  scikit-learn's recommended `CalibratedClassifierCV(SVC(), ensemble=False)` when fitted.
  `predict` is still the SVC's own decision. Probabilities are Platt-scaled on 5-fold CV as
  before, so they barely move (mean difference about 0.004 on test data); multiclass
  probabilities differ a little more, since they are now one-vs-rest. Fitting is slightly
  slower. The model is still listed as `"SVC"` in results. Models saved by earlier versions
  still hold an `SVC(probability=True)` and load as before on scikit-learn below 1.11.

- Development: the lock moves to scikit-learn 1.10.0 and numpy 2.5.5, the versions a fresh
  install of 0.6.0 resolves, so CI tests what users get.

## [0.6.0] - 2026-12-18

### Added

- `h2ml.__version__`, read from the installed package metadata.

### Changed

- `predict_map` draws exactly the requested `bbox`; the map used to shrink to wherever
  data existed, and on wide regions overshot it.
- With `mask_outside_aoa=True`, cells outside the area of applicability are drawn grey
  with a legend entry, instead of looking like open ocean. Cells with missing features
  stay blank, and the sea is no longer painted.
- Requires `h2mare` 0.11.0 or later, which adds these `plot_maps` options and the
  extent fix.
- Requires `scikit-learn` below 1.11. scikit-learn 1.11 removes `SVC(probability=True)`,
  which h2ml's SVC candidate uses, so new installs would break when it is released. The
  cap goes once the SVC is rebuilt for it (#131).
- Development: the lock moves to polars 2.2, optuna 5.1, loguru 0.8 and pandas 3.1.2,
  among others, so CI tests against them; the GitHub Actions move to checkout 7,
  setup-uv 10 and the Pages actions 5.

### Security

- `uv.lock` moves the development-only dependency `filelock` from 4.2.10 to 4.6.1
  (Dependabot alerts on lock handling in `tox`/`virtualenv`); it does not affect installs
  of h2ml.

## [0.5.1] - 2026-12-15

No changes to the package code.

### Security

- `uv.lock` moves the transitive dependency `semver` from 3.1.1 to 3.1.3
  (GHSA-3qgw-g8j9-rcg4, a slow regex in `bump_build()`, which h2ml's dependencies don't
  call). The lockfile only covers development installs; to update an existing
  environment, run `pip install -U semver`.

### Documentation

- The README and docs home page open with the problem h2ml addresses, spatial leakage.
- README: a quick-start example with coordinates and dates (areas and years held out
  together, then the area of applicability); a short table of common options in place
  of the full `PipelineConfig` reference, which stays in the docs; a new "Check how solid
  the result is" section for `multi_metric`, `nested_cv` and `seed_stability`.
- README: a seasonal map of a simulated species under "Spatial inference", reproducible
  with `examples/simulated_species/` (public NOAA ocean data).
- A logo, in the README and as the docs logo and favicon.
- PyPI metadata: spatial keywords and the GIS classifier.

## [0.5.0] - 2026-12-10

### Added

- Year-grouped CV: `PipelineConfig(cv_groups="year")` holds out whole years, cut into
  `n_splits` groups of consecutive years (`YearGroupSplitter`). `year_start_month` sets
  the month a year starts in, and `year_gap` leaves the years next to a test group out
  of its training rows. Requires `store.times`.
- Space-time CV: `space_time=True` (with `cv_groups` and `store.coords`) tests one spatial
  fold in one year group and trains without both (`SpaceTimeSplitter`,
  leave-location-and-time-out), giving up to `n_splits²` folds.
- With `cv_groups`, `holdout_strategy="auto"` resolves to `"time"`, and a time holdout
  takes whole years. `result.cv_type` can be `"year"` or `"space_time"`.
- `PipelineResult.oof_skill()`: pooled out-of-fold Brier score of a binary classifier and its
  Brier skill over each fold's training prevalence (`OOF_BSS`) and over the overall
  prevalence (`OOF_BSS_overall`, for comparing CV designs). A new `[skill]` warning flags a
  winner with `OOF_BSS` ≤ 0, and `multi_metric`'s `runs_df` carries the three columns.
- `PipelineResult.fold_summary()`: rows per fold and the rows its score depends on —
  `Test_rarer`/`Train_rarer` (classification: the rarer class) or
  `Test_nonzero`/`Train_nonzero` (regression: non-zero rows) —, single-class test folds,
  and the spatial fold and years each fold holds out. `plot_space_time_cells` draws a
  space-time run's summary as a spatial fold × year group grid.
- Step 2 can drop low-contribution features: `PipelineConfig(min_importance_share=...)`
  removes, after the correlation and VIF filters, features whose mean |SHAP| is below
  that share (0–1) of the total over the retained features (renormalised, single pass;
  `min_features` still applies). Also available as `remove_low_importance_features`.
- `FeatureSelector.importance_summary()` has a `removed_by` column naming the step-2
  filter that dropped each feature (`correlated`, `vif` or `low_importance`), and
  `shap_importance` colours removed bars by it.

### Changed

- Selection, `[selection]` and `[ranking]` warnings use the splitter's actual fold count
  instead of `n_splits`; failed-fold warnings count a model's own folds.
- For year-grouped CV, `ranking_robustness()` uses the measured test/train fold-size
  ratio in the Nadeau–Bengio SE (`fold_size_ratio`) instead of `1/(k−1)`. Other
  designs are unchanged.
- The area of applicability measures each training row against its fold's actual
  training rows (`build_applicability_domain(train_rows=...)`); unchanged for splitters
  that train on every row outside the fold.
- `[holdout]` warnings and `HoldoutTooThin` messages name the rows they count
  ("rows of its scarcest class" or "non-zero rows") instead of "minority" rows.
- The README, docs home page and package description now say h2ml is built for spatial
  and spatio-temporal modelling; it still runs as general tabular AutoML without
  coordinates.

### Fixed

- `plot_spatial_blocks` draws about ten colorbar ticks instead of one per block above
  20 blocks, so SPCV runs with many blocks stay readable.

## [0.4.2] - 2026-11-11

### Fixed

- `run_step4_only()` on a result that had already been tuned compared the new tuning
  with the old tuned score, and tuned on all features even when the reduced stage had
  won. A rejected second tuning left `best_stage="optimized"` with the first tuning's
  score but no tuned parameters, so `build_final_model()` deployed untuned defaults. It
  now starts again from the step-3 winner.
- Step 4 no longer aborts the run when the first Optuna trial is pruned or fails, or when
  no trial completes. With no completed trial the untuned parameters are kept and a
  `[selection]` warning is added to `cv_warnings`.
- A run with `n_jobs=1` no longer silences warnings for the rest of the session. The
  CV's "ignore" filter was installed in the caller's process and never removed.
- Step 2 no longer fails with `OOF SHAP: every fold failed` for estimators with nested
  parameters, such as `BaggingClassifier(estimator=DecisionTreeClassifier(...))`. Fold
  models are now cloned instead of rebuilt from `get_params()`.
- `run_from_step3()` and `run_step4_only()` on a loaded result with
  `spatial_cv_method="spcv"` scored on different folds than step 1. The splitter was not
  saved and was rebuilt on the reduced features, which SPCV's fold assignment depends
  on, so the default-vs-reduced comparison, `ranking_robustness()` and
  `prefer_reduced_on_tie` paired unmatched folds. `PipelineResult.save()` now writes the
  splitter (`splitter.pkl`), and resuming a result saved without one rebuilds it on the
  full feature set.

### Changed

- `result.splitter` is available after `PipelineResult.load()`, so `build_final_model()`
  on a loaded spatial result builds the local conformal calibration instead of skipping it.

## [0.4.1] - 2026-11-05

### Documentation

- API reference: docstring examples now render as code blocks. `Example:` sections
  were parsed as admonitions, so `>>>` lines showed as nested quotes run together.
- API reference: column and step lists (`Partial runs`, the `summary()` columns of
  `nested_cv`, `seed_stability` and `multi_metric`, `FeatureSelector`'s phases,
  `LocalConformalCalibration`, `compare_results`) render as lists, with `<metric>`
  placeholders kept. `Partial runs` now includes `run_step4_only()`, and
  `compare_results`' `Score_Mean` description matches the user docs.

## [0.4.0] - 2026-11-05

### Added

- `PipelineConfig.holdout_min_minority` drops the holdout, and runs as with
  `holdout_frac=0`, when the drawn split would hold fewer rows than this of its rarest
  class (classification) or of non-zero rows (regression). The decision is recorded as a
  `[holdout] Holdout dropped` warning. Default `None` keeps the current behaviour.
  `split_holdout(min_minority=...)` raises the new `HoldoutTooThin` for the same check.
- `VariogramResult.status` says how far to trust the range: `"ok"`, `"at_bound"` (the
  true range is at least this), `"no_structure"` (a permutation check or the fit found
  none) or `"unknown"` (saved before the field existed).
- `[transform]` warning when a log or sqrt-family winner's out-of-fold total is more than
  20% from the observed total. Inverting these transforms doesn't recover the mean, so
  totals can come out far too low.
- `PipelineConfig(mean_correction="ratio")` makes `build_final_model` rescale predictions
  of log and sqrt-family models so their total matches the observed out-of-fold total
  (clamped to 0.1–10, stored as `FinalModel.mean_ratio`). Conformal scores use the
  corrected predictions, and `DeltaFinalModel` corrects the count part only. Default
  `None`. Rowwise errors usually grow, and CV scores, selection and `holdout_df` stay
  uncorrected.
- `multi_metric` supports regression pipelines: R2, MAE and RMSE (default order) with
  an optional `transforms=` y-transform sweep, shared exactly as for classification
  (step 1 once, steps 2–3 per step-1 winner and transform). Each metric's result still
  equals a separate `run(store, transforms=...)` under that metric. `handle_imbalance`
  is rejected for regression.
- `PipelineConfig(prefer_reduced_on_tie=True)` applies a one-standard-error rule in
  step 3: when the winner uses all features and a reduced-feature candidate is tied
  with it on paired folds (within one Nadeau–Bengio corrected SE), the best-ranked
  tied reduced candidate is selected instead. Step 4 then tunes it on the reduced
  features against its own score. Each switch is logged and recorded in
  `cv_warnings`. Default `False` — selection is unchanged unless enabled.
- Selection robustness check (`h2ml.evaluation.ranking`). After selection in steps 1
  and 3, every candidate is compared with the winner on shared folds (paired
  differences, Nadeau–Bengio corrected SE) and ranked under every metric. Ties with
  the winner, and a winner ranking below 1st on the counterpart-family metric (e.g.
  AUC vs Brier), are added to `cv_warnings`. `PipelineResult.ranking_robustness(step=None)`
  returns the full table and works on loaded results. Advisory only.
- Metric-suitability check in step 1. Warns, using the actual CV folds, when the data
  makes the configured metric unreliable: AUC under class imbalance, single-class
  test folds for AUC/AUCPR, uneven fold prevalence for AUCPR, F1 with class weights,
  low-variance folds for R2, heavy tails for RMSE, zero inflation for MAE. Warnings
  go to `cv_warnings`; the metric is never changed.
- `PipelineConfig(handle_imbalance="auto")` injects `class_weight="balanced"` only
  when the input target's minority-class ratio is below 0.1 (the same threshold as
  the imbalance warning). It is decided when each run starts, including on resume
  via `run_from_step3` / `run_step4_only`. `True` and `False` behave as before.
- `PipelineConfig(spcv_use_target=False)` assigns SPCV folds from location and
  covariates alone, so targets on the same rows and `X` share folds. Default `True` —
  CV folds are unchanged.
- More `[holdout]` warnings in `cv_warnings`: a size more than 25% from `holdout_frac`
  and, for regression, fewer than 20 non-zero rows on a target with zeros, or a mean or
  non-zero rate more than 2× from the dev rows. The under-30-rows warning moved there
  from the log, so it survives `save`/`load`.
- Constant-prediction guard. Models with no prediction spread in any fold are excluded
  from selection in steps 1 and 3 and skipped by `prefer_reduced_on_tie`, and a tuned
  flat model is rejected in step 4. `[selection]` warnings name them and say when one
  would have won. If every candidate is flat, the best is kept with a warning and
  step 2 skips SHAP and keeps every feature (`FeatureSelector(keep_all=True)`), instead
  of reducing by column order. Applies to classification too.
- `metric="PoissonDev"` selects regression models on Poisson deviance, for non-negative
  counts or rates. It is pooled like the other regression metrics, works
  in Optuna, and raises an error on negative targets. It is opt-in in `multi_metric`
  (`metrics=[..., "PoissonDev"]`). Every regression fold table also gains
  `PoissonDev_Test` and `PoissonDev_Train`.

### Changed

- **`H2MLPipeline` rejects repeated model names.** Models are looked up by name, so with
  two models of the same name (e.g. two `RandomForestRegressor`s without `name=`) both
  were cross-validated but only the last could be selected, tuned or refitted. Pass
  `name=` to tell them apart.
- **Search spaces no longer fix model settings.** `study.best_params` keeps only sampled
  values, so constants in the built-in spaces (`random_state`/`random_seed`,
  `probability`, `max_iter`, CatBoost's `od_type` and `loss_function`, XGBoost's
  `objective` and `booster`) applied during Optuna trials but not to the tuned or final
  model, and overrode the user's own values in trials. They are removed; only runtime
  settings (`n_jobs`, `thread_count`, `verbose`, `silent`) remain. Trials now use the
  estimator's own seed and settings. `run_study`/`optimize_all` without an estimator start
  from the registry's `default_kwargs`. SVC and SVR get `max_iter=1_000_000` as a registry
  default, so steps 1 and 3 and the final model now share the cap trials always had; this
  only changes an SVM that doesn't converge within it.
- Variogram diagnostic: `FinalModel.variogram` is now fitted on signed residuals and
  honours `spatial_cv_metric`, so haversine runs report km. The practical range can't
  exceed the longest lag. Semivariances use the robust Cressie–Hawkins estimator, so
  existing values change on refit.

- **`wincount`, `winlog` and `winsqrt` now cap at the 99th percentile of non-zero
  values**, not Q3 + 1.5 × IQR, which removed 44–88% of the target total in tests. Runs using
  them need rerunning, while saved models predict as before. Targets with 75% zeros or
  more were skipped by the old rule and now use these transforms. They are also skipped
  less often, because only ties at the top leave nothing above the cap. On log and sqrt
  the cap changes little, so `winlog` left the documented example sweeps.
- **Regression selection now uses pooled scores, so regression runs need rerunning.**
  `PipelineConfig.selection_scoring` defaults to `"pooled"`: R2, MAE or RMSE computed
  once on all out-of-fold rows, in steps 1, 3 and 4, including Optuna trials, and
  reported as `<metric>_Test_Pooled`. This stops small or near-constant folds from
  dominating selection. `best_model_value` holds the pooled score, while
  `best_model_std` stays the fold std. `"fold_mean"` restores the previous rule, apart
  from the fold R2 change below. Classification is unchanged. Results saved earlier keep
  their fold-mean rule when resumed.
- **Fold R2 is NaN on a fold with zero target variance**, where it was 1.0 or 0.0, so
  `R2_Test_Mean` skips such folds. Optuna's `fold_mean` objective keeps sklearn's value,
  because a NaN trial score would stop the study from ranking trials.
- **Spatial holdouts change, so runs with `holdout_frac > 0` and coordinates need
  rerunning.** The holdout is now whole blocks drawn at random up to `holdout_frac`,
  not the single fold closest in size. Sizes follow `holdout_frac`, and holdouts
  represent the dev rows better, but they are less separated from training rows,
  especially with `spcv`. Blocks depend only on coordinates, so the same rows and seed
  give the same holdout for any target or feature set. Dev rows change too, so CV
  scores and selections on those runs can shift.
- **`nested_cv` outer folds no longer use the target** under `spcv`, so their folds
  and scores differ from earlier runs.

- **Breaking:** `FinalModel.predict()` now returns the original y scale when a
  y-transform won, matching `predict_interval()` and `DeltaFinalModel.predict()`.
  Before, it returned the transformed space, so scoring it against `y` was wrong.
  Remove any manual `INVERSE_TRANSFORMS` step after `predict()`, which would now
  invert twice; models saved earlier behave the same way once loaded. `predict_map`
  now maps original-scale values too: it never inverted, so transformed models drew
  log- or sqrt-scale maps. Use `final.estimator.predict()` for the transformed space.
- Steps 1 and 3 rank candidates by a confidence bound built from the fold-centred std
  (each fold's scores minus that fold's median across candidates) instead of the raw
  fold std. The same score orders `ranking_robustness` and therefore the candidate
  `prefer_reduced_on_tie` switches to. The raw std counted fold difficulty that every
  model shares as instability. Under uneven spatial folds, e.g. prevalence from 1 % to
  53 %, it favoured models that hedge every prediction towards the middle: they score
  uniformly mediocre, while a better model is penalised for its one bad fold. This
  changes selections. On 12 presence/absence targets it changed 34 of 60 step-3 picks,
  and 22 of the 29 scorable changes improved the pooled out-of-fold score.
  `select_best(..., fold_df=None)` and `selection_score` keep the raw-std bound.
- `multi_metric`'s default metric order is now explicit: Brier, LogLoss, AUC, AUCPR,
  F1 for classification (was AUC, AUCPR, LogLoss, F1, Brier) and RMSE, R2, MAE for
  regression (was R2, MAE, RMSE). It only changes results when `metrics=` is omitted
  and `reuse_step4="model"`: shared step-4 tuning is now optimised for the proper
  scoring rule rather than AUC/R2. Otherwise only the row order changes.
- The SVC and SVR search spaces are narrowed so HPO trials no longer stall for
  minutes. On noisy data, a linear kernel with large C made libsvm run millions of
  iterations per fit (over 80s for one fit at ~1k rows). Kernels are now `rbf` and
  `linear` (`poly` and `sigmoid` removed, along with SVR's `degree`). `C` ranges
  over 0.01–10 instead of 0.1–100, `max_iter=1_000_000` caps any remaining slow
  fits, and `gamma` for `rbf` is tuned log-uniformly over 1e-4–1. It replaces the
  `"scale"`/`"auto"` choice, which gives nearly the same value once features are
  scaled. Tuned SVC/SVR results will differ from earlier runs.

- `PipelineResult.best_params` now holds only the overrides applied on top of the
  winning estimator (tuned params plus fixed ones like `class_weight`), not the
  registry's full default kwargs. When step 4 is skipped or does not improve it is
  `{}` (or just the fixed overrides).
- `run_study()` accepts optional `estimator` and `requires_scaling` arguments. With
  `estimator`, each trial is `clone(estimator).set_params(**sampled)`.
- The precision–recall metric is renamed from `"AUC_PR"` to `"AUCPR"`, in line
  with `LogLoss` and XGBoost's `aucpr`. Its result columns follow suit
  (`AUC_PR_Test_Mean` → `AUCPR_Test_Mean`, and likewise for `_Train` and `_Gap`).
  Code that reads the old column names directly must be updated.

- The `ImportError` messages in `h2ml/geo/geo_predict.py` no longer tell users to
  install a `[geo]` extra. Since `h2mare` is a core dependency, a failure there
  means a broken install, and the messages now say so.

### Deprecated

- `metric="AUC_PR"` in `PipelineConfig` and `run_study`. It still works, maps to
  `"AUCPR"` and logs a warning. Results saved under the old name load with the
  metric and columns renamed.

### Removed

- The `[geo]` optional extra. It listed `h2mare`, `cartopy` and `polars`, all of
  which the base install already provides — `h2mare` and `polars` are core
  dependencies, and `h2mare` declares `cartopy>=0.23.0` itself — so the extra
  installed nothing. `h2ml.geo.geo_predict` has always worked with the base
  install. Drop the `[geo]` suffix from any pin; installers warn about an unknown
  extra and fall back to the base package, so nothing breaks in the meantime.

### Fixed

- Docs: the `PipelineConfig` tables now list `mean_correction` (and, in the README, the
  holdout, selection and VIF options); `persistence.md` lists the files `save()` actually
  writes; `visualization.md` drops the non-existent `spatial_folds` and shows the real
  `model_scores` and `cv_diagnostics` arguments; `conformal.md` no longer contradicts
  itself on the `local=` default; `compare_results` documents that `metric=` switches
  regression scores from pooled to fold mean. The variogram functions are in the API
  reference. The Pipeline docs section is split into Overview, Configuration, Results
  and Validation & robustness pages; old `pipeline.md#...` anchors for moved sections
  no longer resolve. A new guide covers custom models, the model registry, search spaces
  and `optimize_all`; the Results page documents `CVResult`/`FoldResult`,
  `final_feature_names` and the standalone step-2 filters, and the API reference gains
  pages for them.
- `DeltaFinalModel.variogram` reused the classifier's variogram, fitted on
  probability-scale residuals. It's now fitted on the signed delta residuals
  (P × count minus observed) that the intervals are calibrated on, using the
  classifier's coordinates and `spatial_cv_metric`. With many absences these residuals
  carry presence noise, so abundance structure can read `no_structure` there while
  `delta.reg.variogram` still shows it.
- `predict_map` failed on a fresh install with an `ImportError`: `h2mare` 0.9.0 moved
  `cartopy` to its `viz` extra, and the lock pinned 0.1.1, so nothing caught it. h2ml
  now depends on `h2mare[viz]>=0.9.0`.
- `PipelineResult.best_cv_result` (and so `oof_predictions`, `oof_labels`, the variogram,
  conformal calibration and `cv_diagnostics`) now follows the selected configuration.
  Before, it returned the step-4 CV whenever tuning ran, even if the tuned model was
  rejected, and otherwise the step-3 CV matched by model name only, even when the
  default feature stage won. `CVResult.y_transform` records the transform so step-1
  results can be told apart. Results saved earlier load with it as `None` and match by
  model name.
- `winsorize` returns `None` when its limit sits at the minimum (e.g. ≥ 75 % zeros), so
  the transform is skipped and a training fold keeps its targets. Before, every target
  was clipped to one constant: models predicted exactly 0, and CatBoost raised
  `All train targets are equal`.
- `build_final_model()` refits on the log/sqrt scale when a win* transform has nothing
  to clip on the refit rows. Before, it fitted raw y and then inverted predictions.
- Candidates with failed folds no longer take part in selection when another candidate
  completed every fold. Means over fewer folds favoured models that failed on the hard
  folds. A tuned model with a failed fold is not accepted in step 4.
- `get_oof_shap_values` skips a fold that fails, with a warning, and computes importance
  over the explained rows. It raises only when every fold fails. Before, one failed
  fold lost step 2, and with it the whole metric.
- `multi_metric(reuse_step4="model")` only shares step-4 tuning between metrics whose
  final feature lists match. Before, a matching (model, transform, feature stage) was
  enough, so a later metric with a different "reduced" feature set reused tuned params
  — and their acceptance CV — computed on another feature set.
- `build_final_model()` now keeps `class_weight="balanced"` when `handle_imbalance`
  was active but step 4 did not run (e.g. after `run_step1_to_step3`). Previously
  the final model was refit from registry defaults without the weights CV used.
  The decision is stored as `PipelineResult.class_weight_balanced` and persisted;
  results saved before this change load with it set to `False`.
- `handle_imbalance` now finds supporting models by estimator class rather than
  display name. A model given a custom name (e.g. `make_classifier(..., name="LR")`)
  previously ran CV without `class_weight`, while step 4 and the final model added it.
- `build_final_model()` now refits the estimator cross-validation actually ran,
  instead of rebuilding it from the model registry. Previously a model with a
  custom name (`make_classifier(..., name="LR")`) failed with "not found in
  registry", and constructor arguments (e.g. `LogisticRegression(max_iter=500)`)
  and the wrapper's `requires_scaling` were replaced by registry defaults. Step-4
  Optuna trials and the step-4 CV had the same problem and are fixed too. The
  unfitted winner is stored and persisted as `PipelineResult.best_base_estimator`.
  Results saved before this change keep the old registry-based rebuild.
- `predict_for_year` and `predict_for_year_delta` with `local=True` passed coordinates
  as (lon, lat) to local conformal, which is calibrated on `store.coords` as (lat, lon),
  so intervals used the wrong spatial block's width. Predictions were unaffected.
  Rerun any maps made this way. `store.coords` must be (lat, lon) for `local=True`: a
  model trained on (lon, lat) got correct widths before and needs retraining now.
- A winning estimator that is not in the registry no longer crashes step 4 with
  `KeyError`; it is treated like `opt_enabled=False` and HPO is skipped.
- CatBoostClassifier HPO no longer fails every trial with "Only one of parameters
  ['verbose', 'logging_level', 'verbose_eval', 'silent'] should be set". Its search
  space set `verbose=0` on top of the registry's `silent=True`.

### Documentation

- `<metric>_Test_Mean` columns are now documented as the mean of the per-fold
  held-out scores, as distinct from a single score on the pooled OOF predictions.

## [0.2.0] - 2026-06-05

### Added

- `LocalConformalCalibration.summary()` — per-block (and per-time-bin) calibration
  diagnostics as a DataFrame, with a `used` column showing the fallback level each
  cell resolves to (`compound`/`block`/`global`)
- `SpatialBlockSplitter.plot()` / `SPCVSplitter.plot()` — two-panel block/fold
  scatter; `plot_spatial_blocks` is now exported from `h2ml.plots`

### Changed

- SHAP dependence plots now use LOWESS with a bootstrap confidence band

## [0.1.1]

- Promote `h2mare` and `polars` to core dependencies; fix geo-prediction bugs

## [0.1.0] - 2026-05-07

Initial public release.

### Features

- 4-step AutoML pipeline: model screening (step 1), SHAP feature selection (step 2), reduced-feature CV (step 3), Optuna HPO (step 4)
- Partial-run API: `run_step1_only`, `run_step1_to_step2`, `run_step1_to_step3`, `run_from_step3`, `run_step4_only`
- Spatial cross-validation: `SpatialBlockSplitter` (quantile-grid) and `SPCVSplitter` (AHC cluster ensemble)
- y-transform sweep for regression: `log`, `sqrt`, `count`, `winlog`, `winsqrt`, `wincount`
- Conformal prediction intervals (`FinalModel.predict_interval`) and prediction sets (`FinalModel.predict_set`)
- Optional boosting models via `[boosting]` extra: LightGBM, XGBoost, CatBoost
- Optional spatial inference via `[geo]` extra: `h2ml.geo.geo_predict` (requires `h2mare`)
- Result persistence (`PipelineResult.save` / `load`) and multi-run comparison (`compare_results`)
- Visualization: `pipeline_scores`, `cv_diagnostics`, `shap_importance`, `shap_summary_plot`, `shap_dependence`
- Supports Python 3.11, 3.12, 3.13
