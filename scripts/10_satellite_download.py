"""Download Copernicus Marine L3 NRT altimeter SWH (WAVE_GLO_PHY_SWH_L3_NRT_014_001) for 2024.

Ten missions; variable VAVH; good-quality flags only (value_qc == 1). The cache is one
parquet per (site, mission) in data/satellite/. Needs COPERNICUSMARINE_SERVICE_USERNAME/PASSWORD.

    python scripts/10_satellite_download.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import copernicusmarine as cm
import pandas as pd

from secl_net.config import DATA_DIR, site

MISSIONS = ["s3a", "s3b", "s6a", "j3", "c2", "al", "cfo", "h2b", "h2c", "swon"]
PAD = 0.35  # deg, covers 25 km beyond the outer cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    s, n, w, e = site(a.site)["bounds"]
    out = DATA_DIR / "satellite"
    out.mkdir(parents=True, exist_ok=True)
    for ms in MISSIONS:
        f = out / f"{a.site}_{ms}_{a.year}.parquet"
        if f.exists():
            continue
        try:
            df = cm.read_dataframe(
                dataset_id=f"cmems_obs-wave_glo_phy-swh_nrt_{ms}-l3_PT1S", variables=["VAVH"],
                minimum_latitude=s - PAD, maximum_latitude=n + PAD,
                minimum_longitude=w - PAD, maximum_longitude=e + PAD,
                start_datetime=f"{a.year}-01-01T00:00:00", end_datetime=f"{a.year}-12-31T23:59:59")
        except Exception as exc:  # mission not available in this period/region
            print(ms, "skipped:", exc)
            continue
        df = df.reset_index()
        if "variable" in df.columns:  # long format
            df = df[df["variable"] == "VAVH"]
            if "value_qc" in df.columns:
                df = df[df["value_qc"] == 1]
            df = df.rename(columns={"value": "VAVH"})
        df["mission"] = ms
        df.to_parquet(f)
        print(ms, len(df), "obs")


if __name__ == "__main__":
    main()
