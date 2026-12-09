"""Metrics in physical units (metres). SSIM is computed on scaled fields, as in Table 3."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score

CENTER = (4, 4)


def stats(y_true, y_pred) -> dict:
    a = np.asarray(y_true, np.float64).ravel()
    b = np.asarray(y_pred, np.float64).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    return {
        "rmse": float(np.sqrt(np.mean((b - a) ** 2))),
        "mae": float(np.mean(np.abs(b - a))),
        "bias": float(np.mean(b - a)),
        "r2": float(r2_score(a, b)),
        "corr": float(np.corrcoef(a, b)[0, 1]),
        "n": int(ok.sum()),
    }


def ssim_tf(y_true_scaled, y_pred_scaled, batch=256) -> list[float]:
    """Mean SSIM per lead on 9x9 scaled maps (tf.image.ssim, filter_size=3, sigma=1.5, max_val=1)."""
    import tensorflow as tf

    out = []
    for h in range(y_true_scaled.shape[1]):
        vals = []
        for s in range(0, len(y_true_scaled), batch):
            a = tf.convert_to_tensor(y_true_scaled[s : s + batch, h, :, :, None], tf.float32)
            b = tf.convert_to_tensor(y_pred_scaled[s : s + batch, h, :, :, None], tf.float32)
            vals.append(tf.image.ssim(a, b, max_val=1.0, filter_size=3, filter_sigma=1.5).numpy())
        out.append(float(np.concatenate(vals).mean()))
    return out


def evaluate(y_true_scaled, y_pred_scaled, to_metres, with_ssim=True) -> dict:
    """Full evaluation bundle. Inputs (N, H, 9, 9) in scaled space; `to_metres` inverts SWH scaling."""
    t, p = to_metres(y_true_scaled), to_metres(y_pred_scaled)
    ci, cj = CENTER
    res = {
        "grid": stats(t, p),
        "center": stats(t[:, :, ci, cj], p[:, :, ci, cj]),
        "per_lead_grid": {f"day{i+1}": stats(t[:, i], p[:, i]) for i in range(t.shape[1])},
        "per_lead_center": {f"day{i+1}": stats(t[:, i, ci, cj], p[:, i, ci, cj]) for i in range(t.shape[1])},
    }
    if with_ssim:
        ss = ssim_tf(y_true_scaled, y_pred_scaled)
        res["ssim_per_lead"] = ss
        res["grid"]["ssim"] = float(np.mean(ss))
    return res


def upper_tail(y_true_m, y_pred_m, q=0.95) -> dict:
    """Error statistics on observations at or above quantile q (event diagnostics, Fig. 7)."""
    t, p = np.ravel(y_true_m), np.ravel(y_pred_m)
    thr = np.quantile(t, q)
    m = t >= thr
    return {"threshold": float(thr), **stats(t[m], p[m])}
