"""Draw the README figure and the GitHub social preview from the saved model (2023, simulated species)."""

from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from simulate_and_map import environment

from h2ml.pipeline.final_model import FinalModel

HERE = Path(__file__).parent / "output"
INK, MUTED, LAND, OUTSIDE, VMAX = "#191919", "#666666", "#f3f1ec", "#c4c4c4", 20
CMAP = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
SEASONS = {"Winter": (12, 1, 2), "Spring": (3, 4, 5), "Summer": (6, 7, 8), "Autumn": (9, 10, 11)}
EXTENT = (-40, 0, 30, 54.9)
CREDIT = "Data: NOAA OISST v2.1 (sea temperature), NOAA ETOPO 2022 (depth)"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK})


def seasonal() -> dict:
    model = FinalModel.load(HERE / "model.pkl")
    g = environment().filter(pl.col("time").dt.year() == 2023)
    X = g.select(model.feature_names).to_pandas()
    inside = model.area_of_applicability(X)[1]
    g = g.with_columns(v=pl.Series(np.where(inside, np.maximum(model.predict(X), 0), np.nan)).fill_nan(None))
    lat, lon = np.sort(g["lat"].unique().to_numpy()), np.sort(g["lon"].unique().to_numpy())
    out = {}
    for name, months in SEASONS.items():
        a = g.filter(pl.col("time").dt.month().is_in(months)).group_by("lat", "lon").agg(pl.col("v").mean())
        v, sea = np.full((lat.size, lon.size), np.nan), np.zeros((lat.size, lon.size), bool)
        i, j = np.searchsorted(lat, a["lat"].to_numpy()), np.searchsorted(lon, a["lon"].to_numpy())
        v[i, j], sea[i, j] = a["v"].fill_null(np.nan).to_numpy(), True
        out[name] = (lon, lat, v, sea & np.isnan(v))
        print(
            name,
            f"outside {np.mean(np.isnan(v[sea])):.0%}",
            "p99",
            round(float(np.nanpercentile(v, 99)), 1),
            "max",
            round(float(np.nanmax(v)), 1),
        )
    return out


def panel(ax, data, title, size):
    lon, lat, v, outside = data
    ax.set_facecolor("white")
    grey = matplotlib.colors.ListedColormap([OUTSIDE])
    ax.pcolormesh(lon, lat, np.where(outside, 1.0, np.nan), cmap=grey, transform=ccrs.PlateCarree(), rasterized=True)
    mesh = ax.pcolormesh(lon, lat, v, cmap=CMAP, vmin=0, vmax=VMAX, transform=ccrs.PlateCarree(), rasterized=True)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor=LAND, zorder=2)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.5, edgecolor="#8a8a8a", zorder=3)
    ax.set_extent(EXTENT, ccrs.PlateCarree())
    ax.spines["geo"].set_visible(False)
    ax.set_title(title, loc="left", fontsize=size, color=INK, fontweight="semibold", pad=5)
    return mesh


def colorbar(fig, mesh, rect, size):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="max", ticks=[0, 5, 10, 15, 20])
    cb.outline.set_visible(False)
    cax.tick_params(length=0, labelsize=size, labelcolor=MUTED)
    cax.set_title("Predicted abundance (simulated species)", fontsize=size, color=INK, loc="left", pad=5)


def readme(data):
    proj = ccrs.Mercator()
    fig, axes = plt.subplots(2, 2, figsize=(9, 9.9), subplot_kw={"projection": proj})
    fig.subplots_adjust(left=0.03, right=0.97, top=0.892, bottom=0.125, wspace=0.05, hspace=0.09)
    for ax, (name, d) in zip(axes.flat, data.items(), strict=True):
        mesh = panel(ax, d, name, 12)
    fig.text(0.03, 0.962, "Seasonal predictions for a year the model never saw", fontsize=16, fontweight="bold")
    fig.text(
        0.03,
        0.933,
        "Simulated species, surveyed 2014–2022 between 30° and 46° N, mapped for 2023",
        fontsize=11,
        color=MUTED,
    )
    colorbar(fig, mesh, [0.03, 0.065, 0.42, 0.016], 9.5)
    fig.legend(
        handles=[Patch(color=OUTSIDE, label="Outside the area of applicability: no prediction shown")],
        loc="lower left",
        bbox_to_anchor=(0.5, 0.055),
        frameon=False,
        fontsize=9.5,
    )
    fig.text(0.03, 0.012, CREDIT + ". White sea areas were not modelled.", fontsize=8.5, color=MUTED)
    fig.savefig(HERE / "readme_map.png", dpi=150, facecolor="white")


def social(data):
    fig = plt.figure(figsize=(12.8, 6.4))
    fig.text(0.045, 0.845, "h2ml", fontsize=46, fontweight="bold")
    fig.text(0.045, 0.755, "AutoML for data with a where and a when", fontsize=23, color=MUTED)
    for k, name in enumerate(("Winter", "Summer")):
        ax = fig.add_axes([0.045 + k * 0.465, 0.15, 0.445, 0.52], projection=ccrs.PlateCarree())
        lon, lat, v, out = data[name]
        panel(ax, data[name], name, 17)
        ax.set_extent((-40, 0, 32, 54.9), ccrs.PlateCarree())
        ax.set_aspect("auto")
    fig.text(
        0.045,
        0.055,
        "Simulated species, predicted abundance. Grey: outside the area of applicability. " + CREDIT,
        fontsize=10.5,
        color=MUTED,
    )
    fig.savefig(HERE / "social_preview.png", dpi=100, facecolor="white")


if __name__ == "__main__":
    d = seasonal()
    readme(d)
    social(d)
