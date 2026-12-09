"""Shared setup used by the scripts: load a site, split, scale, and locate outputs."""
from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from . import data
from .config import site, site_output


@dataclass
class SiteData:
    name: str
    cfg: dict
    raw: np.ndarray
    dates: pd.DatetimeIndex
    lat: np.ndarray
    lon: np.ndarray
    scaler: MinMaxScaler
    scaled: dict  # train / val / test / holdout_2025 (scaled)

    def to_m(self, z):
        return data.inverse_swh(z, self.scaler)

    def split_dates(self, key):
        a, b = {"train": ("2005-01-01", "2020-12-31"), "val": ("2021-01-01", "2022-12-31"),
                "test": ("2023-01-01", "2024-12-31"), "holdout_2025": ("2025-01-01", "2025-12-31")}[key]
        return self.dates[(self.dates >= a) & (self.dates <= b)]

    def sequences(self, key, seq_len, horizon):
        return data.make_sequences(self.scaled[key], seq_len, horizon)


def prepare(name: str) -> SiteData:
    cfg = site(name)
    raw, dates, lat, lon = data.load_site(name, sst_celsius=cfg["flags"]["sst_units"] == "celsius")
    parts = data.split(raw, dates)
    sc = data.fit_scaler(parts["train"])
    joblib.dump(sc, site_output(name) / "scaler.pkl")
    scaled = {k: data.transform(sc, v) for k, v in parts.items()}
    return SiteData(name, cfg, raw, dates, lat, lon, sc, scaled)
