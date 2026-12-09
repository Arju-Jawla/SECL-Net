"""Fig. 6 - compare ERA5 and SECL-Net centre-cell SWH with the CMEMS global wave model in 2024.

Product cmems_mod_glo_wav_anfc_0.083deg_PT3H-i, variable VHM0, daily max, nearest valid
point (<= 30 km) to the ERA5 centre cell. Needs COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD.

    python scripts/09_cmems_compare.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import copernicusmarine as cm
import numpy as np
import pandas as pd

from secl_net.config import DATA_DIR, site_output
from secl_net.data import target_start_dates
from secl_net.metrics import CENTER, stats
from secl_net.pipeline import prepare
from secl_net.utils import save_json


def haversine(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    a = ap.parse_args()
    sd = prepare(a.site)
    clat, clon = float(sd.lat[CENTER[0]]), float(sd.lon[CENTER[1]])
    ds = cm.open_dataset(dataset_id="cmems_mod_glo_wav_anfc_0.083deg_PT3H-i", variables=["VHM0"],
                         minimum_latitude=clat - 0.3, maximum_latitude=clat + 0.3,
                         minimum_longitude=clon - 0.3, maximum_longitude=clon + 0.3,
                         start_datetime="2024-01-01T00:00:00", end_datetime="2024-12-31T21:00:00")
    daily = ds["VHM0"].resample(time="1D").max().load()
    valid = daily.notnull().all("time")
    la, lo = np.meshgrid(daily.latitude, daily.longitude, indexing="ij")
    d = np.where(valid, haversine(clat, clon, la, lo), np.inf)
    i, j = np.unravel_index(np.argmin(d), d.shape)
    if d[i, j] > 30:
        raise RuntimeError("no valid CMEMS point within 30 km")
    cmems = daily.isel(latitude=i, longitude=j).to_series()
    cmems.index = pd.DatetimeIndex(cmems.index).normalize()
    cmems.to_csv(DATA_DIR / f"cmems_{a.site}_2024.csv")

    res = {"cmems_point": [float(la[i, j]), float(lo[i, j])], "distance_km": float(d[i, j])}
    for H in (1, 3, 5, 7):
        L = sd.cfg["seq_len"][H]
        d_ = site_output(a.site, "ensemble", f"h{H}")
        yt, yp = sd.to_m(np.load(d_ / "y_true.npy")), sd.to_m(np.load(d_ / "y_pred_ensemble.npy"))
        lead_dates = target_start_dates(sd.split_dates("test"), L, H) + pd.Timedelta(days=H - 1)
        df = pd.DataFrame({"era5": yt[:, -1, 4, 4], "secl": yp[:, -1, 4, 4]}, index=lead_dates)
        df = df[df.index.year == 2024].join(cmems.rename("cmems"), how="inner").dropna()
        res[f"h{H}"] = {"era5_vs_cmems": stats(df.cmems, df.era5), "secl_vs_cmems": stats(df.cmems, df.secl)}
        print(a.site, H, round(res[f"h{H}"]["secl_vs_cmems"]["rmse"], 3))
    save_json(site_output(a.site, "cmems") / "summary.json", res)


if __name__ == "__main__":
    main()
