"""Build the prepared daily file  data/prepared/{Site}_SECL_ready_5vars_2005_2025.nc

Steps (Section 2.2 of the paper):
  1. MSLG = |grad MSL| on the sphere (Pa/m), on the padded 3-hourly field
  2. crop to the 9 x 9 domain
  3. daily maximum of every variable (equivalent of `cdo daymax`)
  4. fill rare land/coast NaNs in SST/SWH by nearest valid neighbour

    python scripts/01_preprocess_era5.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import numpy as np
import xarray as xr

from secl_net.config import DATA_DIR, prepared_file, site

R = 6_371_000.0


def mslg(msl: xr.DataArray) -> xr.DataArray:
    lat = np.deg2rad(msl.latitude)
    per_rad = 180.0 / np.pi  # d/d(degree) -> d/d(radian)
    dpdlat = msl.differentiate("latitude") * per_rad / R
    dpdlon = msl.differentiate("longitude") * per_rad / (R * np.cos(lat))
    g = np.sqrt(dpdlat ** 2 + dpdlon ** 2)
    g.attrs = {"units": "Pa m-1", "long_name": "MSL pressure gradient magnitude"}
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    s, n, w, e = site(a.site)["bounds"]
    files = sorted((DATA_DIR / "raw" / a.site).glob("*.nc"))
    ds = xr.open_mfdataset(files, combine="by_coords")
    if "valid_time" not in ds.dims and "time" in ds.dims:
        ds = ds.rename(time="valid_time")
    ds = ds.sortby("latitude").sortby("longitude")
    ds["mslg"] = mslg(ds["msl"])
    ds = ds.sel(latitude=slice(s, n), longitude=slice(w, e))
    assert ds.sizes["latitude"] == 9 and ds.sizes["longitude"] == 9, ds.sizes
    daily = ds[["sst", "mslg", "u10", "v10", "swh"]].resample(valid_time="1D").max()
    for v in ("sst", "swh"):
        if daily[v].isnull().any():
            daily[v] = daily[v].ffill("longitude").bfill("longitude").ffill("latitude").bfill("latitude")
    daily = daily.sel(valid_time=slice("2005-01-01", "2025-12-31")).load()
    assert daily.sizes["valid_time"] == 7670, daily.sizes
    out = prepared_file(a.site)
    out.parent.mkdir(parents=True, exist_ok=True)
    daily.attrs["history"] = "ERA5 3-hourly -> MSLG (padded) -> crop 9x9 -> daily max (secl_net 01_preprocess_era5.py)"
    daily.to_netcdf(out)
    print("wrote", out, dict(daily.sizes))


if __name__ == "__main__":
    main()
