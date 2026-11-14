"""Generador de un mini-dataset sintético con la MISMA estructura que MVTec AD.

Sirve para: probar el código sin descargar MVTec, los tests y la CI.
Imita una botella vista desde arriba (anillos concéntricos) con tres defectos:
'mancha', 'rotura' y 'rayado'.

    <out>/<category>/train/good/000.png
    <out>/<category>/test/{good,mancha,rotura,rayado}/000.png
    <out>/<category>/ground_truth/{mancha,rotura,rayado}/000_mask.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

DEFECTS = ("mancha", "rotura", "rayado")


def _normal_image(rng: np.random.Generator, size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = size / 2 + rng.uniform(-3, 3)
    cy = size / 2 + rng.uniform(-3, 3)
    r = np.hypot(xx - cx, yy - cy) / size
    base = 200 + rng.uniform(-6, 6)
    img = np.full((size, size), base, dtype=np.float32)
    img[r < 0.40 + rng.uniform(-0.01, 0.01)] = 70 + rng.uniform(-5, 5)    # borde exterior
    img[r < 0.32] = 120 + rng.uniform(-5, 5)                              # hombro
    img[r < 0.18] = 45 + rng.uniform(-5, 5)                               # cuello
    img[r < 0.10] = 15                                                    # boca
    img += 10 * np.sin(2 * np.pi * (xx + yy) / size)                      # iluminación suave
    img += rng.normal(0, 3, img.shape)
    rgb = np.stack([img, img * 0.98, img * 0.95], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _add_defect(img: np.ndarray, defect: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    size = img.shape[0]
    pil = Image.fromarray(img)
    mask = Image.new("L", (size, size), 0)
    draw, mdraw = ImageDraw.Draw(pil), ImageDraw.Draw(mask)
    c = size / 2
    angle = rng.uniform(0, 2 * np.pi)
    if defect == "mancha":
        rad = rng.uniform(0.15, 0.30) * size
        x, y = c + rad * np.cos(angle), c + rad * np.sin(angle)
        w = rng.uniform(0.04, 0.08) * size
        box = [x - w, y - w * 0.7, x + w, y + w * 0.7]
        draw.ellipse(box, fill=(235, 225, 160))
        mdraw.ellipse(box, fill=255)
    elif defect == "rotura":
        r1, r2 = 0.30 * size, 0.42 * size
        da = rng.uniform(0.15, 0.30)
        pts = [
            (c + r1 * np.cos(angle), c + r1 * np.sin(angle)),
            (c + r2 * np.cos(angle - da), c + r2 * np.sin(angle - da)),
            (c + r2 * np.cos(angle + da), c + r2 * np.sin(angle + da)),
        ]
        draw.polygon(pts, fill=(205, 205, 205))
        mdraw.polygon(pts, fill=255)
    elif defect == "rayado":
        r1, r2 = rng.uniform(0.05, 0.15) * size, rng.uniform(0.28, 0.38) * size
        pts = [(c + r1 * np.cos(angle), c + r1 * np.sin(angle)), (c + r2 * np.cos(angle + 0.4), c + r2 * np.sin(angle + 0.4))]
        draw.line(pts, fill=(250, 250, 250), width=max(2, size // 64))
        mdraw.line(pts, fill=255, width=max(2, size // 64))
    else:
        raise ValueError(defect)
    return np.asarray(pil), np.asarray(mask)


def generate(out_dir: str | Path, category: str = "synthetic", n_train: int = 80, n_test_good: int = 12,
             n_per_defect: int = 8, size: int = 256, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    root = Path(out_dir) / category
    (root / "train" / "good").mkdir(parents=True, exist_ok=True)
    (root / "test" / "good").mkdir(parents=True, exist_ok=True)
    for i in range(n_train):
        Image.fromarray(_normal_image(rng, size)).save(root / "train" / "good" / f"{i:03d}.png")
    for i in range(n_test_good):
        Image.fromarray(_normal_image(rng, size)).save(root / "test" / "good" / f"{i:03d}.png")
    for defect in DEFECTS:
        (root / "test" / defect).mkdir(parents=True, exist_ok=True)
        (root / "ground_truth" / defect).mkdir(parents=True, exist_ok=True)
        for i in range(n_per_defect):
            img, mask = _add_defect(_normal_image(rng, size), defect, rng)
            Image.fromarray(img).save(root / "test" / defect / f"{i:03d}.png")
            Image.fromarray(mask).save(root / "ground_truth" / defect / f"{i:03d}_mask.png")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera un dataset sintético con estructura MVTec AD")
    parser.add_argument("--out", default="data/raw")
    parser.add_argument("--category", default="synthetic")
    parser.add_argument("--n-train", type=int, default=80)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    root = generate(args.out, args.category, n_train=args.n_train, size=args.size, seed=args.seed)
    print(f"Dataset sintético creado en {root}")


if __name__ == "__main__":
    main()
