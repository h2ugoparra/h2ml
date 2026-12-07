"""
tests/feature/test_year_cv.py

Tests for YearGroupSplitter, SpaceTimeSplitter and build_splitter's cv_groups routing.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from h2ml.core.spatial_config import SpatialCVConfig
from h2ml.features.spatial_cv import (
    SpaceTimeSplitter,
    SpatialBlockSplitter,
    YearGroupSplitter,
    _contiguous_groups,
    build_splitter,
    season_years,
)


def _dates(years, per_year=20, seed=0):
    """per_year random dates in each of the given calendar years."""
    rng = np.random.default_rng(seed)
    out = []
    for yr in years:
        days = rng.integers(0, 365, per_year)
        out.extend(np.datetime64(f"{yr}-01-01") + days.astype("timedelta64[D]"))
    return np.array(out, dtype="datetime64[D]")


@pytest.fixture
def times10():
    return _dates(range(2010, 2020))


@pytest.fixture
def coords10(times10):
    rng = np.random.default_rng(1)
    return rng.uniform(0, 100, size=(len(times10), 2))


class TestSeasonYears:
    def test_calendar_years(self):
        t = np.array(["2020-01-01", "2020-12-31", "2021-01-01"])
        assert season_years(t).tolist() == [2020, 2020, 2021]

    def test_start_month_keeps_season_together(self):
        t = np.array(["2020-06-30", "2020-07-01", "2020-12-15", "2021-01-15", "2021-06-30", "2021-07-01"])
        assert season_years(t, year_start_month=7).tolist() == [2019, 2020, 2020, 2020, 2020, 2021]


class TestContiguousGroups:
    def test_even_counts(self):
        assert _contiguous_groups(np.array([10] * 6), 3).tolist() == [0, 0, 1, 1, 2, 2]

    def test_groups_are_contiguous_nonempty_and_complete(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = int(rng.integers(2, 30))
            k = int(rng.integers(2, n + 1))
            g = _contiguous_groups(rng.integers(1, 100, n), k)
            assert g[0] == 0 and g[-1] == k - 1
            assert np.all(np.diff(g) >= 0) and np.all(np.diff(g) <= 1)

    def test_dominant_year_still_leaves_every_group_nonempty(self):
        g = _contiguous_groups(np.array([1000, 1, 1, 1]), 4)
        assert g.tolist() == [0, 1, 2, 3]


class TestYearGroupSplitter:
    def test_folds_hold_out_whole_years(self, times10):
        sp = YearGroupSplitter(times10, n_splits=5)
        years = season_years(times10)
        seen = []
        for train, test in sp.split(times10):
            assert set(years[train]).isdisjoint(years[test])
            seen.append(test)
        allt = np.concatenate(seen)
        assert np.array_equal(np.sort(allt), np.arange(len(times10)))
        assert sp.get_n_splits() == 5

    def test_leave_one_year_out(self, times10):
        sp = YearGroupSplitter(times10, n_splits=10)
        years = season_years(times10)
        assert [np.unique(years[te]).size for _, te in sp.split(times10)] == [1] * 10

    def test_year_gap_drops_neighbouring_years(self, times10):
        sp = YearGroupSplitter(times10, n_splits=10, year_gap=1)
        years = season_years(times10)
        for train, test in sp.split(times10):
            (y,) = np.unique(years[test])
            assert not np.isin(years[train], [y - 1, y, y + 1]).any()
            assert np.isin(years[train], [y - 2, y + 2]).any()

    def test_too_few_years_raises(self):
        with pytest.raises(ValueError, match="spans 3 year"):
            YearGroupSplitter(_dates([2010, 2011, 2012]), n_splits=5)

    def test_gap_leaving_no_training_rows_raises(self):
        with pytest.raises(ValueError, match="no training rows"):
            YearGroupSplitter(_dates([2010, 2011, 2012]), n_splits=3, year_gap=2)

    @pytest.mark.parametrize("kwargs", [{"year_start_month": 0}, {"year_start_month": 13}, {"year_gap": -1}])
    def test_invalid_args(self, times10, kwargs):
        with pytest.raises(ValueError):
            YearGroupSplitter(times10, n_splits=5, **kwargs)

    def test_accepts_string_dates(self):
        t = np.array(["2010-05-01", "2011-05-01", "2012-05-01"] * 3)
        sp = YearGroupSplitter(t, n_splits=3)
        assert len(list(sp.split(t))) == 3

    def test_clone_regroups(self, times10):
        sp = YearGroupSplitter(times10, n_splits=5, year_gap=1)
        clone = sp.clone_with_n_splits(3, random_state=7)
        assert clone.get_n_splits() == 3 and clone.year_gap == 1

    def test_row_count_mismatch_raises(self, times10):
        with pytest.raises(ValueError, match="rows"):
            list(YearGroupSplitter(times10, n_splits=5).split(times10[:-1]))


class TestSpaceTimeSplitter:
    def _splitter(self, times, coords, k=3, gap=0):
        return SpaceTimeSplitter(
            SpatialBlockSplitter(coords, n_splits=k, n_blocks_per_fold=2),
            YearGroupSplitter(times, n_splits=k, year_gap=gap),
        )

    def test_train_shares_neither_space_nor_time_with_test(self, times10, coords10):
        sp = self._splitter(times10, coords10)
        space, time = sp.spatial._fold_of_sample, sp.years.group_id_
        for train, test in sp.split(coords10):
            assert np.unique(space[test]).size == 1 and np.unique(time[test]).size == 1
            assert not np.isin(space[train], space[test]).any()
            assert not np.isin(time[train], time[test]).any()

    def test_every_row_tested_exactly_once(self, times10, coords10):
        sp = self._splitter(times10, coords10)
        tests = np.concatenate([te for _, te in sp.split(coords10)])
        assert np.array_equal(np.sort(tests), np.arange(len(times10)))
        assert sp.get_n_splits() == 9
        assert np.array_equal(sp.block_id_, sp.spatial.block_id_)

    def test_year_gap_applies_on_the_time_axis(self, times10, coords10):
        sp = self._splitter(times10, coords10, gap=1)
        years = season_years(times10)
        for train, test in sp.split(coords10):
            lo, hi = years[test].min(), years[test].max()
            assert not ((years[train] >= lo - 1) & (years[train] <= hi + 1)).any()

    def test_empty_cells_are_dropped(self):
        # West half sampled only in 2010–2012, east half only in 2013–2015.
        times = _dates(range(2010, 2016))
        x = np.where(season_years(times) < 2013, 10.0, 90.0) + np.random.default_rng(0).uniform(-5, 5, len(times))
        coords = np.column_stack([np.random.default_rng(1).uniform(0, 100, len(times)), x])
        sp = SpaceTimeSplitter(
            SpatialBlockSplitter(coords, n_splits=2, n_blocks_per_fold=1),
            YearGroupSplitter(times, n_splits=2),
        )
        folds = list(sp.split(coords))
        assert sp.get_n_splits() == len(folds) and all(te.size > 0 for _, te in folds)

    def test_clone_and_pickle(self, times10, coords10):
        sp = self._splitter(times10, coords10)
        clone = sp.clone_with_n_splits(2, random_state=3)
        assert clone.get_n_splits() == 4
        restored = pickle.loads(pickle.dumps(sp))
        for (a_tr, a_te), (b_tr, b_te) in zip(sp.split(coords10), restored.split(coords10), strict=True):
            assert np.array_equal(a_tr, b_tr) and np.array_equal(a_te, b_te)


class TestBuildSplitter:
    def test_year_groups(self, times10, coords10):
        cfg = SpatialCVConfig(cv_groups="year")
        sp = build_splitter("regression", 5, 0, coords=coords10, spatial=cfg, times=times10)
        assert isinstance(sp, YearGroupSplitter)

    def test_space_time(self, times10, coords10):
        cfg = SpatialCVConfig(cv_groups="year", space_time=True)
        sp = build_splitter("regression", 3, 0, coords=coords10, spatial=cfg, times=times10)
        assert isinstance(sp, SpaceTimeSplitter) and isinstance(sp.spatial, SpatialBlockSplitter)

    def test_cv_groups_without_times_raises(self):
        with pytest.raises(ValueError, match="requires times"):
            build_splitter("regression", 3, 0, spatial=SpatialCVConfig(cv_groups="year"))

    def test_space_time_without_coords_raises(self, times10):
        cfg = SpatialCVConfig(cv_groups="year", space_time=True)
        with pytest.raises(ValueError, match="requires coords"):
            build_splitter("regression", 3, 0, spatial=cfg, times=times10)

    def test_space_time_without_cv_groups_raises(self, coords10):
        with pytest.raises(ValueError, match="requires cv_groups"):
            build_splitter("regression", 3, 0, coords=coords10, spatial=SpatialCVConfig(space_time=True))
