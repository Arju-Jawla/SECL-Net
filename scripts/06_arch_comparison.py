"""Table 2 - controlled architecture comparison under shared settings, plus persistence.

    python scripts/06_arch_comparison.py --site Karwar
"""
import argparse

import _common  # noqa: F401
import numpy as np
from tensorflow.keras import callbacks

from secl_net.baselines import ARCHITECTURES, persistence
from secl_net.config import load_training, site_output
from secl_net.metrics import stats
from secl_net.pipeline import prepare
from secl_net.utils import save_json, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[1, 3, 5, 7])
    ap.add_argument("--archs", nargs="+", default=list(ARCHITECTURES))
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds (paper Table 2: 1)")
    a = ap.parse_args()
    c = load_training()["arch_comparison"]
    sd = prepare(a.site)
    out = site_output(a.site, "arch_comparison")
    results = {}
    for H in a.horizons:
        L = sd.cfg["seq_len"][H]
        Xtr, ytr = sd.sequences("train", L, H)
        Xva, yva = sd.sequences("val", L, H)
        Xte, yte = sd.sequences("test", L, H)
        results[f"h{H}"] = {"Persistence": stats(sd.to_m(yte), sd.to_m(persistence(Xte, H)))}
        for name in a.archs:
            runs = []
            for seed in c["seeds"][: a.seeds]:
                set_seed(seed)
                m = ARCHITECTURES[name](Xtr.shape[1:], H, c["dropout"], c["lr"][H], c["l2"])
                m.fit(Xtr, ytr[..., None], validation_data=(Xva, yva[..., None]), epochs=c["epochs"],
                      batch_size=c["batch_size"], verbose=0, callbacks=[
                          callbacks.EarlyStopping(patience=c["es_patience"], restore_best_weights=True),
                          callbacks.ReduceLROnPlateau(factor=0.5, patience=c["lr_patience"], min_lr=c["min_lr"])])
                p = m.predict(Xte, verbose=0)[..., 0]
                runs.append(stats(sd.to_m(yte), sd.to_m(p)))
            results[f"h{H}"][name] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            print(a.site, H, name, round(results[f"h{H}"][name]["rmse"], 4))
    save_json(out / "table2.json", results)


if __name__ == "__main__":
    main()
