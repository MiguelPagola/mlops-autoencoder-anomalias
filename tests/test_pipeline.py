"""Tests de integración: entrenamiento reproducible y salidas del pipeline."""
import json

import keras
import numpy as np

from aeops.train import MODEL_FILE, train


def test_metrics_are_valid(trained):
    m = trained["metrics"]
    for key in ("val_image_auroc", "test_image_auroc", "test_pixel_auroc", "test_f1", "threshold"):
        assert key in m
    for key in ("val_image_auroc", "test_image_auroc", "test_pixel_auroc", "test_f1"):
        assert 0.0 <= m[key] <= 1.0
    assert (trained["report_dir"] / "metrics.json").exists()


def test_model_travels_with_threshold_and_preprocessing(trained, params):
    cfg = json.loads((trained["model_dir"] / "threshold.json").read_text())
    assert cfg["image_size"] == params["data"]["image_size"]
    assert cfg["score"] == params["score"]
    assert cfg["threshold"] == trained["metrics"]["threshold"]


def test_training_is_reproducible(params, prepared, tmp_path):
    """Misma semilla + mismos datos + mismo código = mismos pesos."""
    train(params, out_dir=tmp_path / "a")
    train(params, out_dir=tmp_path / "b")
    wa = keras.models.load_model(tmp_path / "a" / MODEL_FILE, compile=False).get_weights()
    wb = keras.models.load_model(tmp_path / "b" / MODEL_FILE, compile=False).get_weights()
    for a, b in zip(wa, wb):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-6)
