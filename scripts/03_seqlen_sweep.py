"""Phase 2 - train one model per sequence length in {3,5,7,10,15} for each horizon.

Writes outputs/{Site}/seqlen/L{L}_h{H}.json with validation and test metrics.

    python scripts/03_seqlen_sweep.py --site Karwar
"""
import argparse

import _common  # noqa: F401

from _train import hparams, predict, train_one
from secl_net.config import load_sites, load_training, site_output
from secl_net.metrics import evaluate
from secl_net.pipeline import prepare
from secl_net.utils import save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--seq-lens", nargs="+", type=int, default=load_sites()["seq_lens_searched"])
    a = ap.parse_args()
    c = load_training()["seqlen_sweep"]
    sd = prepare(a.site)
    out = site_output(a.site, "seqlen")
    for H in a.horizons:
        for L in a.seq_lens:
            hp = hparams(a.site, L, H)
            f = out / f"L{L}_h{H}.json"
            if f.exists():
                continue
            set_seed(42)
            m, hist = train_one(sd, L, H, hp, c["es_patience"], c["lr_patience"], c["epochs"],
                                out / f"L{L}_h{H}.weights.h5", c["lr_factor"], c["min_lr"])
            res = {"seq_len": L, "horizon": H, "epochs_run": len(hist["loss"])}
            for key in ("val", "test"):
                X, y = sd.sequences(key, L, H)
                res[key] = evaluate(y, predict(sd, m, X), sd.to_m, with_ssim=False)
            save_json(f, res)
            print(a.site, H, L, "val RMSE", round(res["val"]["grid"]["rmse"], 4))


if __name__ == "__main__":
    main()
