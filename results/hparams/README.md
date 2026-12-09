# Published Phase-1 hyperparameters

Copy the six files from the Kaggle dataset (`swh-d2` / `swh-forecasting-data-v1`) here:

```
Mumbai_phase1_best_hparams.json   Karwar_phase1_best_hparams.json   Kochi_phase1_best_hparams.json
Visakhapatnam_phase1_best_hparams.json   Gopalpur_phase1_best_hparams.json   Chennai_phase1_best_hparams.json
```

Note: the original files for Mumbai/Kochi/Visakhapatnam/Chennai were saved as `chennai_...` (lower case) for Chennai — rename to `Chennai_phase1_best_hparams.json`.

Format: `{"seq{L}_h{H}": {"best_config": {"batch_size", "learning_rate", "dropout_rate", "l2_reg"}, ...}}` for
L in {3,5,7,10,15} and H in {1,3,5,7}. With these files present, Phases 2-4 skip the W&B sweep
and use exactly the published hyperparameters.
