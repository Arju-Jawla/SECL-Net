"""Phase 4 - permutation importance, Input x Gradient and InputSE weights (Fig. 4).

Uses run1 of the ensemble for each horizon.

    python scripts/07_interpret.py --site Karwar
"""
import argparse

import _common  # noqa: F401

from _train import hparams
from secl_net.config import load_training, site_output
from secl_net.interpret import input_x_gradient, permutation_importance, se_weights
from secl_net.model import build_from_hparams
from secl_net.pipeline import prepare
from secl_net.utils import save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    a = ap.parse_args()
    c = load_training()["interpret"]
    sd = prepare(a.site)
    for H in a.horizons:
        L = sd.cfg["seq_len"][H]
        m = build_from_hparams(L, H, hparams(a.site, L, H))
        m.load_weights(str(site_output(a.site, "ensemble", f"h{H}") / "run1.weights.h5"))
        X, y = sd.sequences("test", L, H)
        res = {
            "permutation": permutation_importance(m, X, y, sd.to_m, c["n_permute"], c["permutation_seed"],
                                                  clip=sd.cfg["flags"]["clip_predictions"]),
            "input_x_gradient": input_x_gradient(m, X, c["n_grad_samples"]),
            "se_weights": se_weights(m, X),
        }
        save_json(site_output(a.site, "interpret") / f"h{H}.json", res)
        print(a.site, H, {k: round(v["mean_pct_drop"], 1) for k, v in res["permutation"]["features"].items()})


if __name__ == "__main__":
    main()
