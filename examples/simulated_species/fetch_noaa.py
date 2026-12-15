"""Download the public NOAA grids used by simulate_and_map.py (OISST v2.1 monthly SST, ETOPO 2022 depth)."""

from pathlib import Path

import netCDF4
import numpy as np

OUT = Path(__file__).parent / "output" / "noaa.npz"
LON, LAT, YEARS = (-40.0, 0.0), (25.0, 55.0), (2014, 2023)
SST = "https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/sst.mon.mean.nc"
TOPO = (
    "https://www.ngdc.noaa.gov/thredds/dodsC/global/ETOPO2022/60s/60s_bed_elev_netcdf/ETOPO_2022_v1_60s_N90W180_bed.nc"
)

OUT.parent.mkdir(exist_ok=True)
with netCDF4.Dataset(SST) as d:
    lat, lon = d["lat"][:].data, d["lon"][:].data
    t = netCDF4.num2date(d["time"][:], d["time"].units, only_use_cftime_datetimes=False)
    ti = np.array([i for i, x in enumerate(t) if YEARS[0] <= x.year <= YEARS[1]])
    yi = np.where((lat > LAT[0]) & (lat < LAT[1]))[0]
    xi = np.where((lon > LON[0] + 360) & (lon < LON[1] + 360))[0]
    sst = np.concatenate(
        [
            np.ma.filled(d["sst"][c[0] : c[-1] + 1, yi[0] : yi[-1] + 1, xi[0] : xi[-1] + 1].astype(float), np.nan)
            for c in np.array_split(ti, 10)
        ]
    )
    times = np.array([f"{t[i].year}-{t[i].month:02d}-01" for i in ti], dtype="datetime64[D]")
    lat, lon = lat[yi], lon[xi] - 360
with netCDF4.Dataset(TOPO) as d:
    zy, zx = d["lat"][:].data, d["lon"][:].data
    a = np.where((zy > LAT[0]) & (zy < LAT[1]))[0]
    b = np.where((zx > LON[0]) & (zx < LON[1]))[0]
    z = np.ma.filled(d["z"][a[0] : a[-1] + 1, b[0] : b[-1] + 1].astype(float), np.nan)
assert z.shape == (lat.size * 15, lon.size * 15), (z.shape, lat.size, lon.size)
depth = -z.reshape(lat.size, 15, lon.size, 15).mean(axis=(1, 3))  # 1' cells -> 0.25 deg
np.savez_compressed(OUT, sst=sst, depth=depth, lat=lat, lon=lon, times=times)
print(sst.shape, depth.shape, times[[0, -1]], "SST", np.nanmin(sst), np.nanmax(sst), "depth", depth.min(), depth.max())
