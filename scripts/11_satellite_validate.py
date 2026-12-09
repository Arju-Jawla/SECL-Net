"""Table 4 / Fig. 8 - satellite-referenced validation of ERA5 and SECL-Net (2024).

RECONSTRUCTED: the original notebook was not saved. This script re-implements the method
described in Section 2.5 of the paper; check its output against results/paper_tables/table4_satellite.csv
(expected 274-289 matched days per site).

Method
  1. all good-quality (qc == 1) L3 observations from 10 missions, 2024
  2. assign each observation to the nearest 9x9 grid cell if within 25 km
  3. daily median per (date, cell)
  4. pair with ERA5 and the SECL-Net ensemble at the FINAL lead of each horizon
     (target date = 2023-01-01 + index + seq_len + H - 1)
  5. pool all (date, cell) pairs; "matched days" = distinct dates

    python scripts/11_satellite_validate.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import numpy as np
import pandas as pd

from secl_net.config import DATA_DIR, site_output
from secl_net.data import target_start_dates
from secl_net.metrics import stats
from secl_net.pipeline import prepare
from secl_net.utils import save_json

MAX_KM = 25.0


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def load_obs(site_name, year=2024):
    files = sorted((DATA_DIR / "satellite").glob(f"{site_name}_*_{year}.parquet"))
    if not files:
        raise FileNotFoundError("run 10_satellite_download.py first")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    cols = {c.lower(): c for c in df.columns}
    df = df.rename(columns={cols.get("latitude", "latitude"): "lat", cols.get("longitude", "longitude"): "lon",
                            cols.get("time", "time"): "time"})
    df = df[np.isfinite(df["VAVH"]) & (df["VAVH"] > 0)]
    df["date"] = pd.to_datetime(df["time"]).dt.tz_localize(None).dt.normalize()
    return df[df["date"].dt.year == year]


def grid_daily(obs, lat, lon):
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    d = haversine(obs["lat"].values[:, None], obs["lon"].values[:, None], LA.ravel()[None], LO.ravel()[None])
    k = d.argmin(1)
    keep = d[np.arange(len(k)), k] <= MAX_KM
    o = obs[keep].assign(i=k[keep] // len(lon), j=k[keep] % len(lon))
    return o.groupby(["date", "i", "j"])["VAVH"].median().rename("sat").reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    sd = prepare(a.site)
    sat = grid_daily(load_obs(a.site), sd.lat, sd.lon)
    res, pairs_all = {}, []
    for H in (1, 3, 5, 7):
        L = sd.cfg["seq_len"][H]
        d_ = site_output(a.site, "ensemble", f"h{H}")
        yt, yp = sd.to_m(np.load(d_ / "y_true.npy")), sd.to_m(np.load(d_ / "y_pred_ensemble.npy"))
        dates = target_start_dates(sd.split_dates("test"), L, H) + pd.Timedelta(days=H - 1)
        idx = pd.Series(np.arange(len(dates)), index=dates)
        m = sat[sat["date"].isin(dates)].copy()
        n = idx.loc[m["date"]].values
        m["era5"] = yt[n, -1, m["i"], m["j"]]
        m["secl"] = yp[n, -1, m["i"], m["j"]]
        m["horizon"] = H
        pairs_all.append(m)
        res[f"h{H}"] = {"matched_days": int(m["date"].nunique()), "pairs": len(m),
                        "secl_vs_sat": stats(m.sat, m.secl)}
        if H == 1:
            res["era5_vs_sat"] = stats(m.sat, m.era5)
    out = site_output(a.site, "satellite")
    pd.concat(pairs_all).to_csv(out / "pairs.csv", index=False)
    save_json(out / "summary.json", res)
    row = [res["era5_vs_sat"]["rmse"]] + [res[f"h{H}"]["secl_vs_sat"]["rmse"] for H in (1, 3, 5, 7)]
    print(a.site, "RMSE ERA5/h1/h3/h5/h7:", " ".join(f"{v:.3f}" for v in row),
          "| days:", res["h1"]["matched_days"])


if __name__ == "__main__":
    main()
