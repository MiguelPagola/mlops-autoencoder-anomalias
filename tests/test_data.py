"""Tests de datos: el preprocesado y las particiones hacen lo que deben."""
import numpy as np
import pytest

from aeops.data import load_split, preprocess


@pytest.mark.parametrize("shape", [(64, 64, 3), (900, 900, 3), (120, 80, 3)])
def test_preprocess_shape_and_range(shape):
    img = np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8)
    x = preprocess(img[None], 32)
    assert x.shape == (1, 32, 32, 3)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0


def test_preprocess_is_deterministic():
    img = np.random.default_rng(0).integers(0, 256, (1, 50, 50, 3), dtype=np.uint8)
    np.testing.assert_array_equal(preprocess(img, 32), preprocess(img, 32))


def test_splits(params, prepared):
    d = params["data"]
    # el entrenamiento y val_normal solo contienen piezas buenas
    for split in ("train", "val_normal"):
        assert load_split(d["processed_dir"], split)["labels"].sum() == 0
    # val y test contienen normales Y anomalías
    for split in ("val", "test"):
        labels = load_split(d["processed_dir"], split)["labels"]
        assert 0 < labels.sum() < len(labels)


def test_splits_do_not_overlap(params, prepared):
    names = {s: set(load_split(params["data"]["processed_dir"], s)["names"]) for s in ("train", "val_normal", "val", "test")}
    assert not names["train"] & names["val_normal"]
    assert not names["val"] & names["test"]


def test_masks_match_labels(params, prepared):
    test = load_split(params["data"]["processed_dir"], "test")
    has_defect_pixels = test["masks"].reshape(len(test["masks"]), -1).any(axis=1)
    np.testing.assert_array_equal(has_defect_pixels, test["labels"].astype(bool))
