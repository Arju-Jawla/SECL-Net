"""Phase 3 - five-seed ensemble per (site, horizon) at the configured sequence length.

Outputs per horizon in outputs/{Site}/ensemble/h{H}/:
  run{k}.weights.h5, y_true.npy, y_pred_run{k}.npy, y_pred_ensemble.npy (scaled), aggregate.json

aggregate.json holds per-seed test metrics and their mean +/- std (np.std, ddof=0) = Table 3.

    python scripts/05_train_ensemble.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import numpy as np

from _train import hparams, predict, train_one
from secl_net.config import load_training, site_output
from secl_net.metrics import evaluate
from secl_net.pipeline import prepare
from secl_net.utils import save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    a = ap.parse_args()
    c = load_training()["ensemble"]
    sd = prepare(a.site)
    for H in a.horizons:
        L = sd.cfg["seq_len"][H]
        hp = hparams(a.site, L, H)
        out = site_output(a.site, "ensemble", f"h{H}")
        Xte, yte = sd.sequences("test", L, H)
        np.save(out / "y_true.npy", yte)
        preds, runs = [], []
        for k, seed in enumerate(c["seeds"], 1):
            set_seed(seed)
            m, _ = train_one(sd, L, H, hp, c["es_patience"], c["lr_patience"], c["epochs"],
                             out / f"run{k}.weights.h5", c["lr_factor"], c["min_lr"])
            p = predict(sd, m, Xte)
            np.save(out / f"y_pred_run{k}.npy", p)
            preds.append(p)
            runs.append({"seed": seed, **evaluate(yte, p, sd.to_m)["grid"]})
        ens = np.mean(preds, axis=0)
        np.save(out / "y_pred_ensemble.npy", ens)
        agg = {"site": a.site, "horizon": H, "seq_len": L, "hparams": hp, "runs": runs,
               "summary": {k: {"mean": float(np.mean([r[k] for r in runs])),
                               "std": float(np.std([r[k] for r in runs]))}
                           for k in ("mae", "rmse", "r2", "ssim")},
               "ensemble_mean_prediction": evaluate(yte, ens, sd.to_m)}
        save_json(out / "aggregate.json", agg)
        s = agg["summary"]
        print(f"{a.site} h{H} L{L}: RMSE {s['rmse']['mean']:.4f}±{s['rmse']['std']:.4f}  "
              f"R2 {s['r2']['mean']:.4f}  SSIM {s['ssim']['mean']:.4f}")


if __name__ == "__main__":
    main()
