"""
tests/geo/test_predict_map.py

predict_map's hand-off to h2mare's plot_maps: the requested bbox becomes the map
extent, and with mask_outside_aoa each cell carries the share of its rows outside
the AOA so plot_maps can draw fully masked cells as masked.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import polars as pl
import pytest

from h2ml.geo.geo_predict import predict_map

BBOX = (-10.0, 30.0, 0.0, 40.0)


class _FakeModel:
    """Predicts f0; a row is inside the AOA when f1 < 0.5."""

    feature_names = ["f0", "f1"]

    def predict(self, X):
        return X[:, 0]

    def area_of_applicability(self, X):
        inside = X[:, 1] < 0.5
        return X[:, 1], inside


class _FakeIndexer:
    """Two rows (same month) per cell. Cell A: both outside the AOA. Cell B: one
    outside, one inside. Cell C: missing features, so never predicted."""

    def scan(self, dates, bbox, columns):
        rows = [
            # lon, lat, f0, f1
            (-8.0, 32.0, 1.0, 0.9),
            (-8.0, 32.0, 1.0, 0.9),
            (-5.0, 35.0, 2.0, 0.9),
            (-5.0, 35.0, 4.0, 0.1),
            (-2.0, 38.0, None, None),
            (-2.0, 38.0, None, None),
        ]
        return pl.LazyFrame(
            {
                "time": [date(2023, 1, 1 + i % 2) for i in range(len(rows))],
                "lon": [r[0] for r in rows],
                "lat": [r[1] for r in rows],
                "f0": [r[2] for r in rows],
                "f1": [r[3] for r in rows],
            },
            schema_overrides={"f0": pl.Float64, "f1": pl.Float64},
        )


def _plot_maps_call(**kwargs):
    with patch("h2mare.utils.plot.plot_maps") as mock_plot_maps:
        predict_map(_FakeModel(), _FakeIndexer(), ("2023-01-01", "2023-01-31"), BBOX, "pred", **kwargs)
    mock_plot_maps.assert_called_once()
    (df,), plot_kwargs = mock_plot_maps.call_args
    return df, plot_kwargs


def _by_cell(df: pl.DataFrame, col: str) -> dict:
    return {(lon, lat): v for lon, lat, v in df.select("lon", "lat", col).iter_rows()}


class TestPredictMapExtent:
    def test_bbox_is_the_map_extent(self):
        _, kwargs = _plot_maps_call()
        assert kwargs["map_bbox"] == BBOX
        assert "data_bbox" not in kwargs  # deprecated in h2mare 0.11


class TestPredictMapWithoutMask:
    def test_no_mask_column_and_ocean_left_as_default(self):
        df, kwargs = _plot_maps_call()
        assert "mask_col" not in kwargs
        assert "ocean_color" not in kwargs
        assert _by_cell(df, "pred")[(-5.0, 35.0)] == pytest.approx(3.0)


class TestPredictMapMaskOutsideAoa:
    def test_mask_column_and_label_are_forwarded(self):
        df, kwargs = _plot_maps_call(mask_outside_aoa=True)
        assert kwargs["mask_col"] in df.columns
        assert kwargs["mask_label"] == "Outside the area of applicability"
        assert kwargs["ocean_color"] is None

    def test_each_cell_holds_its_share_of_rows_outside_the_aoa(self):
        df, kwargs = _plot_maps_call(mask_outside_aoa=True)
        share = _by_cell(df, kwargs["mask_col"])
        assert share[(-8.0, 32.0)] == pytest.approx(1.0)  # every row outside → drawn masked
        assert share[(-5.0, 35.0)] == pytest.approx(0.5)  # mixed → shows the inside mean
        assert share[(-2.0, 38.0)] is None  # never predicted → blank, not masked

    def test_predictions_outside_the_aoa_are_still_nulled(self):
        df, _ = _plot_maps_call(mask_outside_aoa=True)
        pred = _by_cell(df, "pred")
        assert pred[(-8.0, 32.0)] is None
        assert pred[(-5.0, 35.0)] == pytest.approx(4.0)
