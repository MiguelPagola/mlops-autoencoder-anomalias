"""Tests de la detección de deriva."""
import numpy as np

from aeops.monitor import drift_report, perturb, psi


def _sample(rng, n, shift=0.0):
    return {
        "score": rng.normal(1.0, 0.1, n),
        "brillo": rng.normal(0.5 + shift, 0.01, n),
        "contraste": rng.normal(0.3, 0.01, n),
        "nitidez": rng.normal(0.005, 0.0005, n),
    }


def test_same_distribution_is_not_drift():
    rng = np.random.default_rng(0)
    report = drift_report(_sample(rng, 200), _sample(rng, 200), threshold=1.3)
    assert not report["deriva"]


def test_small_but_significant_shift_is_not_relevant():
    rng = np.random.default_rng(0)
    # media desplazada 0,5 desviaciones típicas: significativo con muchas muestras, pero no relevante
    report = drift_report(_sample(rng, 2000), _sample(rng, 2000, shift=0.005), threshold=1.3)
    assert report["tests"]["brillo"]["p_value"] < 0.01
    assert not report["tests"]["brillo"]["deriva"]


def test_large_shift_is_drift():
    rng = np.random.default_rng(0)
    report = drift_report(_sample(rng, 50), _sample(rng, 50, shift=0.05), threshold=1.3)
    assert report["tests"]["brillo"]["deriva"] and report["deriva"]


def test_psi_is_zero_for_identical_samples():
    x = np.random.default_rng(0).normal(size=500)
    assert psi(x, x) < 1e-6


def test_perturb_brightness():
    img = np.full((10, 10, 3), 100, np.uint8)
    assert perturb(img, brillo=0.5).mean() == 50
