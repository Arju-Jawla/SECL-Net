"""Training helper shared by Phase 2 and Phase 3."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import callbacks

from secl_net.config import REPO_ROOT, site_output
from secl_net.model import build_from_hparams
from secl_net.utils import read_json


def rmse_scaled(y_true, y_pred):
    return tf.sqrt(tf.reduce_mean(tf.square(y_true - y_pred)))


def phase1_file(site_name):
    """Published sweep results (copied from Kaggle) take priority over a fresh sweep."""
    for f in (REPO_ROOT / "results" / "hparams" / f"{site_name}_phase1_best_hparams.json",
              site_output(site_name, "hparams") / f"{site_name}_phase1_best_hparams.json"):
        if f.exists():
            return f
    raise FileNotFoundError(f"No Phase 1 hparams for {site_name}: run 02_sweep_hparams.py "
                            "or copy {site}_phase1_best_hparams.json into results/hparams/")


def hparams(site_name, L, H):
    """Best Phase-1 config for (seq_len L, horizon H): json[f"seq{L}_h{H}"]["best_config"]."""
    return read_json(phase1_file(site_name))[f"seq{L}_h{H}"]["best_config"]


def train_one(sd, L, H, hp, es_patience, lr_patience, epochs, ckpt_path, lr_factor=0.5, min_lr=1e-6):
    flags = sd.cfg["flags"]
    monitor = flags["checkpoint_monitor"]
    extra = [rmse_scaled] if monitor == "val_rmse_scaled" else []
    Xtr, ytr = sd.sequences("train", L, H)
    Xva, yva = sd.sequences("val", L, H)
    m = build_from_hparams(L, H, hp, extra_metrics=extra)
    cbs = [callbacks.EarlyStopping(monitor, mode="min", patience=es_patience, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(monitor, mode="min", factor=lr_factor, patience=lr_patience, min_lr=min_lr),
           callbacks.ModelCheckpoint(str(ckpt_path), monitor=monitor, mode="min", save_best_only=True, save_weights_only=True)]
    hist = m.fit(Xtr, ytr[..., None], validation_data=(Xva, yva[..., None]), epochs=epochs,
                 batch_size=int(hp["batch_size"]), callbacks=cbs, verbose=2)
    m.load_weights(str(ckpt_path))
    return m, hist.history


def predict(sd, model, X):
    p = model.predict(X, verbose=0)[..., 0]
    return np.clip(p, 0, 1) if sd.cfg["flags"]["clip_predictions"] else p
