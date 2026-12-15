"""Seasonal map of a SIMULATED species: real NOAA environment, invented animal, real h2ml workflow."""

from pathlib import Path

import numpy as np
import polars as pl
from h2mare.storage import ParquetIndexer
from scipy.stats import spearmanr

from h2ml import H2MLPipeline, PipelineConfig, PipelineData
from h2ml.geo.geo_predict import predict_map

HERE = Path(__file__).parent / "output"
FEATURES = ["sst", "sst_front", "depth"]


def environment() -> pl.DataFrame:
    d = np.load(HERE / "noaa.npz")
    lat, lon, sst, depth = d["lat"], d["lon"], d["sst"], d["depth"]
    km = 27.8  # 0.25 deg of latitude
    gy = np.gradient(sst, axis=1) / km
    gx = np.gradient(sst, axis=2) / (km * np.cos(np.radians(lat))[None, :, None])
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    n = len(d["times"])
    df = pl.DataFrame(
        {
            "time": np.repeat(d["times"], la.size),
            "lat": np.tile(la.ravel(), n).astype("float64"),
            "lon": np.tile(lo.ravel(), n).astype("float64"),
            "sst": sst.ravel(),
            "sst_front": (np.hypot(gx, gy) * 100).ravel(),  # degC per 100 km
            "depth": np.tile(depth.ravel(), n),
        }
    )
    med = (pl.col("lon") > -5.5) & pl.col("lat").is_between(30, 43)
    return df.filter(~med & (pl.col("depth") > 0) & pl.all_horizontal(pl.col(FEATURES).is_finite()))


def true_abundance(df: pl.DataFrame) -> np.ndarray:
    """The invented rule: likes ~18 degC, fronts, and waters shallower than the abyssal plain."""
    sst, front, depth = (df[c].to_numpy() for c in FEATURES)
    return (
        12 * np.exp(-(((sst - 18) / 2.8) ** 2) / 2) * (0.5 + np.minimum(front, 2)) / (1 + np.exp((depth - 3800) / 700))
    )


def main() -> None:
    env = environment()
    rng = np.random.default_rng(7)

    # Survey: 2014-2022, only 30-46 N, so colder and warmer waters are never sampled
    surveyed = env.filter((pl.col("time").dt.year() <= 2022) & pl.col("lat").is_between(30, 46))
    obs = surveyed[np.sort(rng.choice(len(surveyed), 2000, replace=False))]
    y = rng.poisson(true_abundance(obs) * rng.gamma(4, 1 / 4, len(obs))).astype(float)
    print(f"rows {len(y)}, zeros {np.mean(y == 0):.0%}, mean {y.mean():.2f}, max {y.max():.0f}")

    store = PipelineData.from_frame(
        obs.select(FEATURES).to_pandas(),
        y=y,
        coords=obs.select("lat", "lon").to_numpy(),
        times=obs["time"].to_numpy(),
    )
    config = PipelineConfig(
        task_type="regression",
        metric="R2",
        spatial_cv_metric="haversine",
        cv_groups="year",
        space_time=True,
        n_splits=3,
        n_trials=20,
    )
    result = H2MLPipeline(config).run(store)
    print("winner", result.best_model_name, result.best_stage, result.cv_type, result.best_model_value)
    print("warnings", result.cv_warnings)
    final = result.build_final_model()
    final.save(HERE / "model.pkl")

    # Map 2023, a year outside the survey
    grid = env.filter(pl.col("time").dt.year() == 2023)
    X = grid.select(final.feature_names).to_pandas()
    inside = final.area_of_applicability(X)[1]
    rho = spearmanr(final.predict(X)[inside], true_abundance(grid)[inside])[0]
    print(f"2023: {inside.mean():.0%} of cells inside the AOA; Spearman vs truth inside {rho:.2f}")

    root = HERE / "store"
    if not root.exists():
        ParquetIndexer(root).add_data(grid)
    predict_map(
        model=final,
        indexer=ParquetIndexer(root),
        dates=("2023-01-01", "2023-12-31"),
        bbox=(-40, 25, 0, 55),
        target_col="Simulated abundance",
        agg_by="season",
        mask_outside_aoa=True,
        save_path=HERE / "map_raw.png",
    )


if __name__ == "__main__":
    main()
