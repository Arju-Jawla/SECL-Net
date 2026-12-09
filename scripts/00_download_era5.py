"""Download ERA5 single-level fields for one site (2005-2025).

Requires a Copernicus CDS account. Credentials come from ~/.cdsapirc or the
environment variables CDSAPI_URL / CDSAPI_KEY - never commit them.

    python scripts/00_download_era5.py --site Karwar
"""
import argparse
import os

import _common  # noqa: F401
import cdsapi

from secl_net.config import DATA_DIR, site

PAD = 0.5  # degrees of padding so MSL gradients at the domain edge are centred
VARS = ["sea_surface_temperature", "mean_sea_level_pressure",
        "10m_u_component_of_wind", "10m_v_component_of_wind",
        "significant_height_of_combined_wind_waves_and_swell"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--years", default="2005-2025")
    a = ap.parse_args()
    s, n, w, e = site(a.site)["bounds"]
    y0, y1 = map(int, a.years.split("-"))
    out = DATA_DIR / "raw" / a.site
    out.mkdir(parents=True, exist_ok=True)
    kw = {}
    if os.environ.get("CDSAPI_KEY"):
        kw = dict(url=os.environ.get("CDSAPI_URL", "https://cds.climate.copernicus.eu/api"),
                  key=os.environ["CDSAPI_KEY"])
    c = cdsapi.Client(**kw)
    for y in range(y0, y1 + 1):
        f = out / f"era5_{a.site}_{y}.nc"
        if f.exists():
            print("skip", f); continue
        c.retrieve("reanalysis-era5-single-levels", {
            "product_type": ["reanalysis"], "variable": VARS, "year": [str(y)],
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(0, 24, 3)],   # 3-hourly
            "area": [n + PAD, w - PAD, s - PAD, e + PAD],
            # ASSUMPTION: wave fields (native 0.5 deg) interpolated to 0.25 deg by CDS.
            # The original files were regridded with CDO; the exact operator is unknown.
            "grid": [0.25, 0.25],
            "data_format": "netcdf", "download_format": "unarchived",
        }, str(f))
        print("saved", f)


if __name__ == "__main__":
    main()
