"""Tests del modelo y de la puntuación."""
import numpy as np
import pytest
import tensorflow as tf

from aeops.model import build_autoencoder, make_loss
from aeops.scoring import anomaly_maps, image_scores


@pytest.mark.parametrize("size,depth", [(32, 2), (64, 3), (128, 4)])
def test_autoencoder_output_matches_input(size, depth):
    model = build_autoencoder(size, base_filters=4, depth=depth, latent_dim=8)
    x = np.random.default_rng(0).random((2, size, size, 3), dtype=np.float32)
    y = model(x)
    assert y.shape == x.shape
    assert float(tf.reduce_min(y)) >= 0.0 and float(tf.reduce_max(y)) <= 1.0  # salida sigmoide


def test_invalid_image_size_raises():
    with pytest.raises(ValueError):
        build_autoencoder(100, base_filters=4, depth=4, latent_dim=8)  # 100 no es divisible por 16


@pytest.mark.parametrize("loss", ["mse", "ssim", "mse_ssim"])
def test_losses_are_zero_for_perfect_reconstruction(loss):
    x = tf.random.uniform((2, 32, 32, 3), seed=0)
    assert float(make_loss(loss)(x, x)) == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("method", ["l2", "ssim"])
def test_defect_increases_score(method):
    rng = np.random.default_rng(0)
    clean = rng.random((1, 64, 64, 3), dtype=np.float32) * 0.2 + 0.4
    defect = clean.copy()
    defect[:, 20:30, 20:30, :] = 1.0  # "mancha" blanca
    reconstruction = clean  # el autoencoder solo sabe reconstruir piezas buenas
    s_clean = image_scores(anomaly_maps(clean, reconstruction, method), "max")
    s_defect = image_scores(anomaly_maps(defect, reconstruction, method), "max")
    assert s_defect[0] > s_clean[0]


def test_anomaly_map_localizes_defect():
    clean = np.full((1, 64, 64, 3), 0.5, dtype=np.float32)
    defect = clean.copy()
    defect[:, 40:50, 10:20, :] = 1.0
    amap = anomaly_maps(defect, clean, "l2")[0]
    row, col = np.unravel_index(amap.argmax(), amap.shape)
    assert 40 <= row < 50 and 10 <= col < 20
