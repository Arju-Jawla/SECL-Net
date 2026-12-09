"""Persistence and the four comparison architectures of Table 2."""
from __future__ import annotations

import numpy as np
from tensorflow.keras import Input, Model, layers, losses, regularizers
from tensorflow.keras.optimizers import Adam

from .data import SWH
from .model import build_secl_net


def persistence(X: np.ndarray, horizon: int) -> np.ndarray:
    """Repeat the last observed SWH field for every lead (scaled space). Used for Table 2 and Fig. 5."""
    last = X[:, -1, :, :, SWH]
    return np.repeat(last[:, None], horizon, axis=1)


def _compile(m, lr):
    m.compile(optimizer=Adam(lr, clipnorm=1.0), loss=losses.Huber(delta=1.0), metrics=["mae"])
    return m


def _head(x, horizon, dropout, H=9, W=9):
    x = layers.Flatten()(x) if len(x.shape) > 2 else x
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(horizon * H * W)(x)
    return layers.Reshape((horizon, H, W, 1))(x)


def build_cnn(shape, horizon, dropout, lr, l2):
    reg = regularizers.l2(l2) if l2 > 0 else None
    L, H, W, C = shape
    inp = Input(shape)
    x = layers.Permute((2, 3, 1, 4))(inp)
    x = layers.Reshape((H, W, L * C))(x)
    for f in (64, 32):
        x = layers.Conv2D(f, 3, activation="relu", padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.Conv2D(16, 3, activation="relu", padding="same", kernel_regularizer=reg)(x)
    return _compile(Model(inp, _head(x, horizon, dropout)), lr)


def build_conv3d(shape, horizon, dropout, lr, l2):
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = Input(shape)
    x = inp
    for i, f in enumerate((32, 32, 16)):
        x = layers.Conv3D(f, 3, activation="relu", padding="same", kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
        if i == 1:
            x = layers.MaxPooling3D((2, 1, 1), padding="same")(x)
    return _compile(Model(inp, _head(x, horizon, dropout)), lr)


def build_cnn_lstm(shape, horizon, dropout, lr, l2):
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = Input(shape)
    x = layers.TimeDistributed(layers.Conv2D(32, 3, activation="relu", padding="same", kernel_regularizer=reg))(inp)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.Dropout(dropout))(x)
    x = layers.TimeDistributed(layers.Conv2D(16, 3, activation="relu", padding="same", kernel_regularizer=reg))(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x = layers.LSTM(64, kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    return _compile(Model(inp, _head(x, horizon, dropout)), lr)


def build_convlstm(shape, horizon, dropout, lr, l2):
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = Input(shape)
    x = inp
    for f, rs in ((64, True), (32, True), (16, False)):
        x = layers.ConvLSTM2D(f, 3, activation="relu", padding="same", return_sequences=rs, kernel_regularizer=reg)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(dropout)(x)
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    return _compile(Model(inp, _head(x, horizon, dropout)), lr)


def build_secl(shape, horizon, dropout, lr, l2):
    return build_secl_net(shape[0], horizon, dropout, lr, l2)


ARCHITECTURES = {
    "CNN": build_cnn,
    "Conv3D": build_conv3d,
    "CNN+LSTM": build_cnn_lstm,
    "ConvLSTM": build_convlstm,
    "SECL-Net": build_secl,
}
