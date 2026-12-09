"""SECL-Net architecture: TimeDistributed InputSE -> Conv2D x2 -> GAP -> LSTM -> Dense -> H x 9 x 9 fields."""
from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import Input, Model, layers, losses, regularizers


@tf.keras.utils.register_keras_serializable()
class InputSE5(layers.Layer):
    """Squeeze-and-Excitation applied directly to the 5 physical input channels.

    gap = spatial mean of each channel -> Dense(5, relu) -> Dense(5, sigmoid, bias=1)
    -> channel-wise rescaling of the input field. Layer and sub-layer names match the
    published checkpoints so that saved .keras files load with custom_objects={"InputSE5": InputSE5}.
    """

    def __init__(self, n_channels: int = 5, **kwargs):
        super().__init__(**kwargs)
        self.n_channels = n_channels

    def build(self, input_shape):
        self.fc1 = layers.Dense(self.n_channels, activation="relu", name="ise_fc1")
        self.fc2 = layers.Dense(self.n_channels, activation="sigmoid", bias_initializer="ones", name="ise_fc2")
        self.fc1.build((None, self.n_channels))
        self.fc2.build((None, self.n_channels))
        super().build(input_shape)

    def get_scale(self, inputs):
        return self.fc2(self.fc1(tf.reduce_mean(inputs, axis=[1, 2])))

    def call(self, inputs):
        return inputs * self.get_scale(inputs)[:, tf.newaxis, tf.newaxis, :]

    def compute_output_shape(self, input_shape):
        return input_shape

    def compute_output_spec(self, input_spec):
        return input_spec

    def get_config(self):
        cfg = super().get_config()
        cfg["n_channels"] = self.n_channels
        return cfg


def build_secl_net(seq_len: int, horizon: int, dropout: float, lr: float, l2: float,
                   grid=(9, 9), n_features: int = 5, extra_metrics=()) -> Model:
    """Build and compile SECL-Net (45,789 params at H=1; 108,483 at H=7)."""
    reg = regularizers.l2(l2) if l2 > 0 else None
    H, W = grid
    inp = Input(shape=(seq_len, H, W, n_features))
    x = layers.TimeDistributed(InputSE5(n_features), name="input_se")(inp)
    x = layers.TimeDistributed(layers.Conv2D(32, 3, activation="relu", padding="same", kernel_regularizer=reg))(x)
    x = layers.TimeDistributed(layers.BatchNormalization())(x)
    x = layers.TimeDistributed(layers.Dropout(dropout))(x)
    x = layers.TimeDistributed(layers.Conv2D(16, 3, activation="relu", padding="same", kernel_regularizer=reg))(x)
    x = layers.TimeDistributed(layers.GlobalAveragePooling2D())(x)
    x = layers.LSTM(64, kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(horizon * H * W)(x)
    out = layers.Reshape((horizon, H, W, 1))(x)
    model = Model(inp, out, name="SECL_Net")
    metrics = ["mae", *extra_metrics]
    model.compile(optimizer=tf.keras.optimizers.Adam(lr, clipnorm=1.0),
                  loss=losses.Huber(delta=1.0), metrics=metrics)
    return model


def build_from_hparams(seq_len: int, horizon: int, hp: dict, extra_metrics=()) -> Model:
    return build_secl_net(seq_len, horizon, float(hp["dropout_rate"]),
                          float(hp["learning_rate"]), float(hp["l2_reg"]), extra_metrics=extra_metrics)


def load_frozen(path) -> Model:
    return tf.keras.models.load_model(path, custom_objects={"InputSE5": InputSE5}, compile=False)
