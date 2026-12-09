"""Frozen-model evaluation on 2025 (Fig. 5): SECL-Net ensemble vs persistence.

Windows whose whole target trajectory lies in 2025 (N = 365 - H + 1). Inputs may use
late-December 2024. Same prepared file and the same 2005-2020 scaler as training.

    python scripts/08_eval_2025.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import numpy as np

from _train import hparams, predict
from secl_net.baselines import persistence
from secl_net.config import load_training, site_output
from secl_net.data import windows_2025
from secl_net.metrics import evaluate
from secl_net.model import build_from_hparams
from secl_net.pipeline import prepare
from secl_net.utils import save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--runs", type=int, default=len(load_training()["ensemble"]["seeds"]))
    a = ap.parse_args()
    sd = prepare(a.site)
    span = np.concatenate([sd.scaled["test"][-366:], sd.scaled["holdout_2025"]])  # 2024 + 2025
    dates = sd.dates[(sd.dates >= "2024-01-01")]
    out = site_output(a.site, "eval_2025")
    summary = {}
    for H in a.horizons:
        L = sd.cfg["seq_len"][H]
        X, y, tdates = windows_2025(span, dates, L, H)
        m = build_from_hparams(L, H, hparams(a.site, L, H))
        preds = []
        for k in range(1, a.runs + 1):
            m.load_weights(str(site_output(a.site, "ensemble", f"h{H}") / f"run{k}.weights.h5"))
            preds.append(predict(sd, m, X))
        ens = np.mean(preds, axis=0)
        np.save(out / f"h{H}_y_true.npy", y)
        np.save(out / f"h{H}_y_pred.npy", ens)
        summary[f"h{H}"] = {"n": len(X), "first_target": str(tdates[0].date()),
                            "secl_net": evaluate(y, ens, sd.to_m),
                            "persistence": evaluate(y, persistence(X, H), sd.to_m)}
        s = summary[f"h{H}"]
        print(f"{a.site} h{H}: SECL {s['secl_net']['grid']['rmse']:.3f} m  vs persistence "
              f"{s['persistence']['grid']['rmse']:.3f} m")
    save_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
