"""Data loading, chronological splitting, scaling and windowing.

One prepared NetCDF file per site holds daily-maximum fields 2005-01-01..2025-12-31
on a 9 x 9 grid with variables sst, mslg, u10, v10, swh (see scripts/01_preprocess_era5.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.preprocessing import MinMaxScaler

from .config import load_sites, prepared_file

SWH = 4  # index of the SWH channel (target)


def load_site(name: str, sst_celsius: bool | None = None):
    """Return (raw array (T, 9, 9, 5) float32, DatetimeIndex, lat, lon)."""
    features = load_sites()["features"]
    with xr.open_dataset(prepared_file(name)) as ds:
        dates = pd.DatetimeIndex(ds.valid_time.values).normalize()
        raw = np.stack(
            [ds[v].transpose("valid_time", "latitude", "longitude").values for v in features],
            axis=-1,
        ).astype(np.float32)
        lat, lon = ds.latitude.values, ds.longitude.values
    if sst_celsius and raw[..., 0].mean() > 200:
        raw[..., 0] -= 273.15  # no effect on scaled values; kept for parity with legacy code
    if not np.isfinite(raw).all():
        raise ValueError(f"{name}: non-finite values in prepared file")
    return raw, dates, lat, lon


def split(raw: np.ndarray, dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Calendar split from configs/sites.yaml (train / val / test / holdout_2025)."""
    out = {}
    for key, (a, b) in load_sites()["split"].items():
        m = (dates >= a) & (dates <= b)
        out[key] = raw[m]
    assert (len(out["train"]), len(out["val"]), len(out["test"])) == (5844, 730, 731)
    return out


def fit_scaler(train: np.ndarray) -> MinMaxScaler:
    """Min-max scaler fitted on the training period only, per channel."""
    sc = MinMaxScaler()
    sc.fit(train.reshape(-1, train.shape[-1]))
    return sc


def transform(sc: MinMaxScaler, arr: np.ndarray) -> np.ndarray:
    return sc.transform(arr.reshape(-1, arr.shape[-1])).reshape(arr.shape).astype(np.float32)


def inverse_swh(z: np.ndarray, sc: MinMaxScaler) -> np.ndarray:
    """Scaled SWH -> metres (x = (z - min_) / scale_)."""
    return (np.asarray(z, dtype=np.float64) - sc.min_[SWH]) / sc.scale_[SWH]


def make_sequences(scaled: np.ndarray, seq_len: int, horizon: int):
    """Split-local windows. X: (N, L, 9, 9, 5)   y: (N, H, 9, 9) scaled SWH.

    Sample i uses days i..i+L-1 and predicts days i+L..i+L+H-1.
    Windows never cross split boundaries (same as the published code).
    """
    n = len(scaled) - seq_len - horizon + 1
    if n <= 0:
        raise ValueError("Not enough days for this seq_len/horizon")
    X = np.stack([scaled[i : i + seq_len] for i in range(n)]).astype(np.float32)
    y = np.stack([scaled[i + seq_len : i + seq_len + horizon, :, :, SWH] for i in range(n)]).astype(np.float32)
    return X, y


def target_start_dates(split_dates: pd.DatetimeIndex, seq_len: int, horizon: int) -> pd.DatetimeIndex:
    """Date of the first forecast lead for every window produced by make_sequences."""
    n = len(split_dates) - seq_len - horizon + 1
    return split_dates[seq_len : seq_len + n]


def windows_2025(scaled_2024_2025: np.ndarray, dates: pd.DatetimeIndex, seq_len: int, horizon: int):
    """Frozen-model 2025 windows: every lead of the target trajectory lies in 2025.

    `scaled_2024_2025` covers 2024-01-01..2025-12-31 so that early-January inputs
    can draw on December 2024. N = 365 - H + 1.
    """
    X, Y, tdates = [], [], []
    for s in range(len(dates) - seq_len - horizon + 1):
        t0, t1 = s + seq_len, s + seq_len + horizon
        if dates[t0].year == 2025 and dates[t1 - 1].year == 2025:
            X.append(scaled_2024_2025[s:t0])
            Y.append(scaled_2024_2025[t0:t1, :, :, SWH])
            tdates.append(dates[t0])
    assert len(X) == 365 - horizon + 1
    return np.asarray(X, np.float32), np.asarray(Y, np.float32), pd.DatetimeIndex(tdates)
