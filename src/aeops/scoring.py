"""De reconstrucciones a mapas de anomalía y puntuaciones por imagen.

    imagen x, reconstrucción r  ->  mapa de error (H, W)  ->  puntuación (escalar)

Se usa igual en evaluación y en producción (pyfunc / API).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

_C1 = 0.01**2
_C2 = 0.03**2


def _to_gray(x: np.ndarray) -> np.ndarray:
    return x @ np.array([0.299, 0.587, 0.114], dtype=x.dtype)


def ssim_map(x: np.ndarray, r: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """SSIM local por píxel (N,H,W) entre lotes de imágenes en [0,1] (N,H,W,3)."""
    a, b = _to_gray(x), _to_gray(r)
    s = (0, sigma, sigma)  # no suavizar entre imágenes del lote
    mu_a, mu_b = gaussian_filter(a, s), gaussian_filter(b, s)
    var_a = gaussian_filter(a * a, s) - mu_a**2
    var_b = gaussian_filter(b * b, s) - mu_b**2
    cov = gaussian_filter(a * b, s) - mu_a * mu_b
    num = (2 * mu_a * mu_b + _C1) * (2 * cov + _C2)
    den = (mu_a**2 + mu_b**2 + _C1) * (var_a + var_b + _C2)
    return num / den


def anomaly_maps(x: np.ndarray, r: np.ndarray, method: str = "ssim", smoothing_sigma: float = 2.0) -> np.ndarray:
    """Mapa de anomalía (N,H,W): valores altos = zona mal reconstruida."""
    if method == "l2":
        maps = np.mean((x - r) ** 2, axis=-1)
    elif method == "ssim":
        maps = 1.0 - ssim_map(x, r)
    else:
        raise ValueError(f"Mapa desconocido: {method} (usa l2 | ssim)")
    if smoothing_sigma and smoothing_sigma > 0:
        maps = gaussian_filter(maps, (0, smoothing_sigma, smoothing_sigma))
    return maps.astype(np.float32)


def image_scores(maps: np.ndarray, reduction: str = "max") -> np.ndarray:
    """Puntuación por imagen a partir del mapa (N,)."""
    flat = maps.reshape(len(maps), -1)
    if reduction == "max":
        return flat.max(axis=1)
    if reduction == "p99":
        return np.percentile(flat, 99, axis=1)
    if reduction == "mean":
        return flat.mean(axis=1)
    raise ValueError(f"Reducción desconocida: {reduction} (usa max | p99 | mean)")


def input_stats(x: np.ndarray) -> dict[str, list[float]]:
    """Estadísticos sencillos de las imágenes de entrada (para vigilar la deriva).

    brillo = media, contraste = desviación típica, nitidez = varianza del laplaciano.
    """
    from scipy.ndimage import laplace

    gray = _to_gray(np.asarray(x, dtype=np.float32))
    sharpness = np.array([laplace(g).var() for g in gray])
    return {
        "brillo": gray.mean(axis=(1, 2)).round(6).tolist(),
        "contraste": gray.std(axis=(1, 2)).round(6).tolist(),
        "nitidez": sharpness.round(8).tolist(),
    }


def reconstruct(model, x: np.ndarray, batch_size: int = 32) -> np.ndarray:
    return model.predict(x, batch_size=batch_size, verbose=0)


def score_images(model, x: np.ndarray, score_cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Devuelve (reconstrucciones, mapas, puntuaciones)."""
    r = reconstruct(model, x)
    maps = anomaly_maps(x, r, score_cfg["map"], score_cfg["smoothing_sigma"])
    return r, maps, image_scores(maps, score_cfg["reduction"])
