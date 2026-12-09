# SECL-Net

**An efficient and interpretable deep learning framework for regional multi-day significant wave height forecasting**

[![Paper](https://img.shields.io/badge/Continental%20Shelf%20Research-305%20(2027)%20105852-blue)](https://doi.org/10.1016/j.csr.2026.105852)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.csr.2026.105852-informational)](https://doi.org/10.1016/j.csr.2026.105852)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![Project page](https://img.shields.io/badge/project-page-orange)](https://arju-jawla.github.io/SECL-Net/)

Arju, Prashant Kumar, Harshit Tiwari, Nitin Singha, Kalpesh Patil, T.M. Balakrishnan, Rajni — NIT Delhi.
Corresponding author: Prashant Kumar (prashantkumar@nitdelhi.ac.in).

SECL-Net takes a short history of five ERA5 daily-maximum fields on a 9 × 9 grid (0.25°) —
**SST, mean-sea-level-pressure gradient (MSLG), U10, V10 and SWH** — and predicts the full SWH map for the next
1, 3, 5 or 7 days. An input-level Squeeze-and-Excitation block re-weights the five channels before a
CNN → LSTM backbone. The model has 45,789 parameters at a 1-day horizon.

Six Indian coastal sites are covered: Mumbai, Karwar, Kochi (west coast); Visakhapatnam, Gopalpur, Chennai (east coast).

| Site | 1-day RMSE (m) | 7-day RMSE (m) | 7-day R² | 7-day SSIM |
|---|---|---|---|---|
| Mumbai | 0.185 | 0.365 | 0.803 | 0.938 |
| Karwar | 0.182 | 0.353 | 0.776 | 0.929 |
| Kochi | 0.160 | 0.291 | 0.738 | 0.944 |
| Visakhapatnam | 0.215 | 0.418 | 0.559 | 0.923 |
| Gopalpur | 0.238 | 0.462 | 0.567 | 0.923 |
| Chennai | 0.195 | 0.382 | 0.471 | 0.931 |

(Table 3 of the paper, 2023–2024 test period, mean of five seeds; full ± std in `results/paper_tables/`.)

## Repository layout

```
configs/      sites.yaml (domains, sequence lengths, per-site protocol), training.yaml (all hyperparameter settings)
src/secl_net/ model, data/windowing, metrics, baselines, interpretability
scripts/      00–11 numbered pipeline stages + make_figures.py + run_site.sh
results/      paper_tables/ (Tables 2-4 as CSV), hparams/ (published Phase-1 sweep results)
tests/        unit tests and data-integrity checks
docs/         GitHub Pages project page, reproducibility notes
```

## Quick start

```bash
git clone https://github.com/Arju-Jawla/SECL-Net && cd SECL-Net
conda env create -f environment.yml && conda activate secl-net     # or: pip install -r requirements.txt && pip install -e .
pytest                                                              # 6 pass, data tests skip until data exist
python scripts/make_figures.py --paper-only                         # charts from the published tables, no data needed
```

### Full reproduction for one site

You need a free [Copernicus CDS](https://cds.climate.copernicus.eu) account (ERA5) and a
[Copernicus Marine](https://marine.copernicus.eu) account (CMEMS wave model and altimetry).
**Credentials are read from the environment / `~/.cdsapirc` and are never stored in this repository.**

```bash
export CDSAPI_KEY=...                                   # or ~/.cdsapirc
export COPERNICUSMARINE_SERVICE_USERNAME=... COPERNICUSMARINE_SERVICE_PASSWORD=...
export WANDB_API_KEY=...                                # only if you re-run the Phase-1 sweep
bash scripts/run_site.sh Karwar
```

| Stage | Script | Paper element |
|---|---|---|
| ERA5 download | `00_download_era5.py` | Sec. 2.1 |
| MSLG + daily max → prepared file | `01_preprocess_era5.py` | Sec. 2.2 |
| Hyperparameter sweep (20 Bayesian sweeps × 10 trials) | `02_sweep_hparams.py` | Sec. 2.4 |
| Sequence-length sweep {3,5,7,10,15} | `03_seqlen_sweep.py`, `04_select_seqlen.py` | Sec. 3.1 |
| 5-seed ensemble | `05_train_ensemble.py` | Table 3, Figs. 3, 5 |
| Architecture comparison + persistence | `06_arch_comparison.py` | Table 2 |
| Permutation / Input×Gradient / SE weights | `07_interpret.py` | Fig. 4 |
| Frozen-model 2025 evaluation | `08_eval_2025.py` | Fig. 5 |
| CMEMS wave-model comparison | `09_cmems_compare.py` | Fig. 6 |
| Altimeter download and validation | `10_satellite_download.py`, `11_satellite_validate.py` | Table 4, Fig. 8 |
| Figures | `make_figures.py` | Figs. 3-8 |

Copy the six published `*_phase1_best_hparams.json` files into `results/hparams/` (see the README there) and the sweep is
skipped, so training uses exactly the published hyperparameters. For a quick end-to-end check set `SECL_SMOKE=1`
(1 epoch, 2 seeds).

### Data and trained weights

Raw ERA5/CMEMS data are redistributable only through their providers, so this repository ships scripts rather than data.
Prepared daily files, trained weights (`run{1..5}.weights.h5`), scalers and `y_pred_ensemble.npy` / `aggregate.json`
per site and horizon are provided as a release asset (see *Releases*).

## Protocol details and known deviations

The six sites were run in two stages (the original four for the first submission, Karwar and Gopalpur during revision), and a few protocol
details differ between them. They do not change the conclusions, but anyone re-running the code should know about them;
they are encoded explicitly as `pipeline: legacy | revision` in `configs/sites.yaml` and listed in full in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Citation

```bibtex
@article{arju2027secl,
  title   = {SECL-Net: An efficient and interpretable deep learning framework for regional multi-day significant wave height forecasting},
  author  = {Arju and Kumar, Prashant and Tiwari, Harshit and Singha, Nitin and Patil, Kalpesh and Balakrishnan, T.M. and Rajni},
  journal = {Continental Shelf Research},
  volume  = {305},
  pages   = {105852},
  year    = {2027},
  doi     = {10.1016/j.csr.2026.105852}
}
```

## License

Code: MIT. ERA5 and CMEMS data remain subject to their providers' licences (Copernicus licence).
