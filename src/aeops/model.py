"""Autoencoder convolucional y funciones de pérdida.

Idea: si solo ve piezas buenas, aprende a reconstruir piezas buenas. Donde hay
un defecto, la reconstrucción falla -> error de reconstrucción alto -> anomalía.

Ojo: el cuello de botella debe ser pequeño y SIN skip connections; si el
autoencoder es demasiado potente aprende la identidad y también reconstruye
los defectos (y deja de detectarlos).
"""
from __future__ import annotations

import keras
import tensorflow as tf
from keras import layers


def build_autoencoder(image_size: int, base_filters: int, depth: int, latent_dim: int,
                      batch_norm: bool = False) -> keras.Model:
    if image_size % (2**depth) != 0:
        raise ValueError(f"image_size={image_size} debe ser divisible por 2**depth={2**depth}")

    inputs = keras.Input(shape=(image_size, image_size, 3), name="imagen")
    x = inputs
    # Encoder: cada bloque divide la resolución por 2
    for i in range(depth):
        x = layers.Conv2D(base_filters * 2**i, 4, strides=2, padding="same", name=f"enc_conv{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(momentum=0.9, name=f"enc_bn{i}")(x)
        x = layers.LeakyReLU(0.2, name=f"enc_act{i}")(x)

    reduced = image_size // 2**depth
    channels = base_filters * 2 ** (depth - 1)
    x = layers.Flatten(name="aplanar")(x)
    z = layers.Dense(latent_dim, name="latente")(x)  # <- cuello de botella

    # Decoder: simétrico al encoder
    x = layers.Dense(reduced * reduced * channels, name="dec_dense")(z)
    x = layers.Reshape((reduced, reduced, channels), name="dec_reshape")(x)
    for i in reversed(range(depth)):
        filters = base_filters * 2 ** max(i - 1, 0)
        x = layers.Conv2DTranspose(filters, 4, strides=2, padding="same", name=f"dec_deconv{i}")(x)
        if batch_norm:
            x = layers.BatchNormalization(momentum=0.9, name=f"dec_bn{i}")(x)
        x = layers.LeakyReLU(0.2, name=f"dec_act{i}")(x)
    outputs = layers.Conv2D(3, 3, padding="same", activation="sigmoid", name="reconstruccion")(x)
    return keras.Model(inputs, outputs, name="autoencoder")


# --------------------------------------------------------------------------- #
# Pérdidas
# --------------------------------------------------------------------------- #
def ssim_loss(y_true, y_pred):
    return 1.0 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))


def make_loss(name: str, ssim_weight: float = 0.5):
    if name == "mse":
        return keras.losses.MeanSquaredError(name="mse")
    if name == "ssim":
        return ssim_loss
    if name == "mse_ssim":
        mse = keras.losses.MeanSquaredError()

        def mse_ssim(y_true, y_pred):
            return (1 - ssim_weight) * mse(y_true, y_pred) + ssim_weight * ssim_loss(y_true, y_pred)

        return mse_ssim
    raise ValueError(f"Pérdida desconocida: {name} (usa mse | ssim | mse_ssim)")
