"""Pick the sequence length per horizon from Phase 2 results.

--rule val_grid_rmse   (default, recommended: validation only)
--rule test_center_r2  (what the four original sites used; reproduces the paper exactly)

Prints the choice next to the value stored in configs/sites.yaml.
"""
import argparse

import _common  # noqa: F401

from secl_net.config import site, site_output
from secl_net.utils import read_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--rule", choices=["val_grid_rmse", "test_center_r2"], default=None)
    a = ap.parse_args()
    s = site(a.site)
    rule = a.rule or s["flags"]["seqlen_selection"]
    for H in (1, 3, 5, 7):
        rows = [r for f in sorted(site_output(a.site, "seqlen").glob(f"L*_h{H}.json")) if (r := read_json(f))]
        if not rows:
            continue
        if rule == "val_grid_rmse":
            best = min(rows, key=lambda r: r["val"]["grid"]["rmse"])
        else:
            best = max(rows, key=lambda r: r["test"]["center"]["r2"])
        print(f"{a.site} h{H}: rule={rule} -> L={best['seq_len']}   (config uses L={s['seq_len'][H]})")


if __name__ == "__main__":
    main()
