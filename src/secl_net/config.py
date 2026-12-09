"""Load YAML configuration and resolve repository paths."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"

# Data and outputs can live anywhere; override with environment variables.
DATA_DIR = Path(os.environ.get("SECL_DATA_DIR", REPO_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("SECL_OUTPUT_DIR", REPO_ROOT / "outputs"))


@lru_cache
def load_sites() -> dict:
    with open(CONFIG_DIR / "sites.yaml") as f:
        cfg = yaml.safe_load(f)
    for s in cfg["sites"].values():
        s["seq_len"] = {int(k): int(v) for k, v in s["seq_len"].items()}
    return cfg


@lru_cache
def load_training() -> dict:
    with open(CONFIG_DIR / "training.yaml") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("SECL_SMOKE"):  # quick end-to-end check: 1 epoch, 2 seeds, 2 trials
        for sec in cfg.values():
            for k in ("epochs", "epochs_per_trial"):
                if k in sec:
                    sec[k] = 1
            if "seeds" in sec:
                sec["seeds"] = sec["seeds"][:2]
        cfg["sweep"]["trials_per_combo"] = 2
        cfg["interpret"]["n_permute"] = 2
    return cfg


def site(name: str) -> dict:
    """Return a site's config merged with its pipeline flags."""
    cfg = load_sites()
    if name not in cfg["sites"]:
        raise KeyError(f"Unknown site {name!r}. Choose from {list(cfg['sites'])}")
    s = dict(cfg["sites"][name])
    s["name"] = name
    s["flags"] = cfg["pipelines"][s["pipeline"]]
    return s


def prepared_file(name: str) -> Path:
    """Path of the prepared 5-variable daily file for a site."""
    return DATA_DIR / "prepared" / f"{name}_SECL_ready_5vars_2005_2025.nc"


def site_output(name: str, *parts: str) -> Path:
    p = OUTPUT_DIR / name
    for part in parts:
        p = p / part
    p.mkdir(parents=True, exist_ok=True)
    return p
