"""Phase 1 - Bayesian hyperparameter sweep with Weights & Biases (10 trials x 10 epochs).

One sweep per (sequence length, horizon) = 20 sweeps per site, as in the paper.
Set WANDB_API_KEY in the environment (never commit it). Results go to
outputs/{Site}/hparams/{Site}_phase1_best_hparams.json  as {"seq{L}_h{H}": {"best_config": {...}, "score": ...}}
(the same format as the original Kaggle files; published files in results/hparams/ take priority).

    python scripts/02_sweep_hparams.py --site Karwar --horizons 1 3 5 7
"""
import argparse

import _common  # noqa: F401
import numpy as np
import wandb

from secl_net.config import load_training, site_output
from secl_net.model import build_from_hparams
from secl_net.pipeline import prepare
from secl_net.utils import read_json, save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--seq-lens", nargs="+", type=int, default=[3, 5, 7, 10, 15])
    ap.add_argument("--project", default="SECL-Net")
    a = ap.parse_args()
    cfg = load_training()["sweep"]
    sd = prepare(a.site)
    by_val_rmse = sd.cfg["flags"]["hparam_selection"] == "val_rmse_m"

    out_file = site_output(a.site, "hparams") / f"{a.site}_phase1_best_hparams.json"
    results = read_json(out_file, {})
    for H, L in [(H, L) for H in a.horizons for L in a.seq_lens]:
        key = f"seq{L}_h{H}"
        if key in results:
            continue
        Xtr, ytr = sd.sequences("train", L, H)
        Xva, yva = sd.sequences("val", L, H)
        best = {"score": np.inf}

        def trial():
            nonlocal best
            run = wandb.init()
            hp = dict(run.config)
            set_seed(42)
            m = build_from_hparams(L, H, hp)
            h = m.fit(Xtr, ytr[..., None], validation_data=(Xva, yva[..., None]),
                      epochs=cfg["epochs_per_trial"], batch_size=int(hp["batch_size"]), verbose=0)
            if by_val_rmse:
                p = m.predict(Xva, verbose=0)[..., 0]
                score = float(np.sqrt(np.mean((sd.to_m(p) - sd.to_m(yva)) ** 2)))
            else:
                score = float(h.history["val_loss"][-1])
            wandb.log({"score": score})
            if score < best["score"]:
                best = {"score": score, **hp}
            run.finish()

        sweep = {"method": cfg["method"], "metric": {"name": "score", "goal": "minimize"},
                 "parameters": {
                     "batch_size": {"values": cfg["space"]["batch_size"]},
                     "learning_rate": cfg["space"]["learning_rate"],
                     "dropout_rate": {"values": cfg["space"]["dropout_rate"]},
                     "l2_reg": {"values": cfg["space"]["l2_reg"]}}}
        sid = wandb.sweep(sweep, project=f"{a.project}-phase1-{a.site}")
        wandb.agent(sid, trial, count=cfg["trials_per_combo"])
        score = best.pop("score")
        results[key] = {"best_config": best, "score": score}
        save_json(out_file, results)
        print(a.site, key, results[key])


if __name__ == "__main__":
    main()
