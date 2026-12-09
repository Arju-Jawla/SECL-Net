"""Permutation importance, Input x Gradient and SE channel weights (Fig. 4)."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.metrics import r2_score

from .metrics import CENTER

FEATURE_NAMES = ["SST", "MSLG", "U10", "V10", "SWH_lag"]


def _center_r2(model, X, y_scaled, to_m, clip):
    p = model.predict(X, verbose=0)[..., 0]
    if clip:
        p = np.clip(p, 0.0, 1.0)
    ci, cj = CENTER
    return r2_score(to_m(y_scaled)[:, :, ci, cj].ravel(), to_m(p)[:, :, ci, cj].ravel())


def permutation_importance(model, X, y_scaled, to_m, n_repeats=10, seed=42, clip=True) -> dict:
    """% drop of centre-pixel R2 when one channel is shuffled across samples."""
    rng = np.random.default_rng(seed)
    base = _center_r2(model, X, y_scaled, to_m, clip)
    out = {"baseline_r2": float(base), "features": {}}
    for fi, name in enumerate(FEATURE_NAMES):
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[..., fi] = X[rng.permutation(len(X))][..., fi]
            r2 = _center_r2(model, Xp, y_scaled, to_m, clip)
            drops.append((base - r2) / (abs(base) + 1e-8) * 100)
        out["features"][name] = {"mean_pct_drop": float(np.mean(drops)), "std_pct_drop": float(np.std(drops))}
    return out


def input_x_gradient(model, X, n_samples=200, seed=0) -> dict:
    """Mean |grad(mean prediction) * input| per (lag, feature).

    Row 0 is the OLDEST day (t-(L-1)); the last row is the most recent day (t-0).
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n_samples, len(X)), replace=False)
    x = tf.constant(X[idx], tf.float32)
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = tf.reduce_mean(model(x, training=False))
    g = tape.gradient(loss, x).numpy()
    ig = np.abs(g * X[idx]).mean(axis=(0, 2, 3))  # (L, 5)
    L = X.shape[1]
    return {"lag_labels": [f"t-{L-1-i}" for i in range(L)], "features": FEATURE_NAMES, "values": ig.tolist()}


def se_weights(model, X, n=100) -> dict:
    """Average InputSE scale per channel (first time step of up to n windows)."""
    se = model.get_layer("input_se").layer
    s = se.get_scale(tf.constant(X[:n, 0], tf.float32)).numpy().mean(axis=0)
    return dict(zip(FEATURE_NAMES, map(float, s)))
