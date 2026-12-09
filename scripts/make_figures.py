"""Figures from the outputs of the pipeline (and, with --paper-only, from results/paper_tables).

    python scripts/make_figures.py                 # everything that has outputs available
    python scripts/make_figures.py --paper-only    # summary charts from the published tables

Figures are written to figures/.
"""
import argparse

import _common  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from secl_net.config import OUTPUT_DIR, REPO_ROOT, load_sites
from secl_net.utils import read_json

FIG = REPO_ROOT / "figures"
TABLES = REPO_ROOT / "results" / "paper_tables"
SITES = list(load_sites()["sites"])  # west coast first, then east
HZ = [1, 3, 5, 7]
plt.rcParams.update({"figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", FIG / f"{name}.png")


def paper_figures():
    t3 = pd.read_csv(TABLES / "table3_secl_net_test.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, m, lab in zip(axes, ["rmse", "r2", "ssim"], ["RMSE (m)", "R²", "SSIM"]):
        for s in SITES:
            d = t3[t3.site == s]
            ax.errorbar(d.horizon_days, d[f"{m}_mean"], d[f"{m}_std"], marker="o", ms=3, capsize=2, label=s)
        ax.set(xticks=HZ, xlabel="Lead time (days)", ylabel=lab)
    axes[0].legend(frameon=False, fontsize=7)
    save(fig, "table3_skill_vs_horizon")

    t2 = pd.read_csv(TABLES / "table2_arch_7day_rmse.csv").set_index("site")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    t2.drop(columns="Conv3D").plot.bar(ax=ax, width=0.8, rot=0)
    ax.set(ylabel="7-day grid RMSE (m)", xlabel="")
    ax.legend(frameon=False, ncol=5, fontsize=7)
    save(fig, "table2_architecture_rmse")

    t4 = pd.read_csv(TABLES / "table4_satellite.csv").set_index("site")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    cols = ["rmse_era5", "rmse_h1", "rmse_h3", "rmse_h5", "rmse_h7"]
    for s in SITES:
        ax.plot(range(5), t4.loc[s, cols], marker="o", label=s)
    ax.set(xticks=range(5), xticklabels=["ERA5", "1 d", "3 d", "5 d", "7 d"], ylabel="RMSE vs altimetry (m)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "table4_satellite_rmse")


def fig4_interpret():
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5), sharey=True)
    for ax, s in zip(axes.ravel(), SITES):
        rows = []
        for H in HZ:
            r = read_json(OUTPUT_DIR / s / "interpret" / f"h{H}.json")
            if r:
                rows.append({k: v["mean_pct_drop"] for k, v in r["permutation"]["features"].items()})
        if not rows:
            ax.set_visible(False); continue
        pd.DataFrame(rows, index=[f"{H} d" for H in HZ[: len(rows)]]).T.plot.barh(ax=ax, width=0.8)
        ax.set(title=s, xlabel="Centre R² drop (%)")
        ax.legend(frameon=False, fontsize=6)
    save(fig, "fig4_permutation_importance")


def fig5_2025():
    rows = []
    for s in SITES:
        r = read_json(OUTPUT_DIR / s / "eval_2025" / "summary.json")
        for H in HZ:
            if r and f"h{H}" in r:
                rows.append({"site": s, "H": H, "SECL-Net": r[f"h{H}"]["secl_net"]["grid"]["rmse"],
                             "Persistence": r[f"h{H}"]["persistence"]["grid"]["rmse"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharey=True)
    for ax, s in zip(axes.ravel(), SITES):
        d = df[df.site == s]
        ax.plot(d.H, d["SECL-Net"], "o-", label="SECL-Net")
        ax.plot(d.H, d["Persistence"], "s--", label="Persistence")
        ax.set(title=s, xticks=HZ, xlabel="Lead (days)", ylabel="2025 grid RMSE (m)")
    axes[0, 0].legend(frameon=False)
    save(fig, "fig5_2025_vs_persistence")


def fig7_p95():
    p95 = pd.read_csv(TABLES / "p95_thresholds.csv").set_index("site").p95_swh_m
    from secl_net.pipeline import prepare
    fig, axes = plt.subplots(len(SITES), 4, figsize=(10, 2.4 * len(SITES)))
    for r, s in enumerate(SITES):
        d0 = OUTPUT_DIR / s / "ensemble"
        if not (d0 / "h1" / "y_true.npy").exists():
            continue
        sd = prepare(s)
        for c, H in enumerate(HZ):
            t = sd.to_m(np.load(d0 / f"h{H}" / "y_true.npy"))[:, -1, 4, 4]
            p = sd.to_m(np.load(d0 / f"h{H}" / "y_pred_ensemble.npy"))[:, -1, 4, 4]
            ax = axes[r, c]
            ext = t >= p95[s]
            ax.scatter(t[~ext], p[~ext], s=3, c="0.7")
            ax.scatter(t[ext], p[ext], s=6, c="C3")
            lim = [0, max(t.max(), p.max()) * 1.05]
            ax.plot(lim, lim, "k-", lw=0.6)
            ax.axvline(p95[s], ls=":", c="C3")
            ax.set(xlim=lim, ylim=lim, title=f"{s} – {H} d", xlabel="ERA5 (m)", ylabel="SECL-Net (m)")
    save(fig, "fig7_p95_scatter")


def fig8_satellite():
    t4 = []
    for s in SITES:
        r = read_json(OUTPUT_DIR / s / "satellite" / "summary.json")
        if r:
            t4.append([s, r["era5_vs_sat"]["rmse"]] + [r[f"h{H}"]["secl_vs_sat"]["rmse"] for H in HZ])
    if not t4:
        return
    df = pd.DataFrame(t4, columns=["site", "ERA5", "1 d", "3 d", "5 d", "7 d"]).set_index("site")
    ref = pd.read_csv(TABLES / "table4_satellite.csv").set_index("site")
    df.to_csv(FIG / "table4_reproduced.csv")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, s in enumerate(df.index):
        ax.plot(range(5), df.loc[s], "o-", c=f"C{i}", label=s)
        ax.plot(range(5), ref.loc[s].iloc[:5], "x:", c=f"C{i}")
    ax.set(xticks=range(5), xticklabels=df.columns, ylabel="RMSE vs altimetry (m)",
           title="reproduced (o) vs published (x)")
    ax.legend(frameon=False, fontsize=7)
    save(fig, "fig8_satellite_validation")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-only", action="store_true")
    a = ap.parse_args()
    paper_figures()
    if not a.paper_only:
        fig4_interpret(); fig5_2025(); fig7_p95(); fig8_satellite()


if __name__ == "__main__":
    main()
