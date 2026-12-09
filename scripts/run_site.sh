#!/usr/bin/env bash
# Full pipeline for one site.   bash scripts/run_site.sh Karwar
set -euo pipefail
S=${1:?site name}
cd "$(dirname "$0")"
python 00_download_era5.py --site "$S"
python 01_preprocess_era5.py --site "$S"
[ -f ../results/hparams/${S}_phase1_best_hparams.json ] || python 02_sweep_hparams.py --site "$S"
python 03_seqlen_sweep.py --site "$S"
python 04_select_seqlen.py --site "$S"
python 05_train_ensemble.py --site "$S"
python 06_arch_comparison.py --site "$S" --horizons 7
python 07_interpret.py --site "$S"
python 08_eval_2025.py --site "$S"
python 09_cmems_compare.py --site "$S"
python 10_satellite_download.py --site "$S"
python 11_satellite_validate.py --site "$S"
