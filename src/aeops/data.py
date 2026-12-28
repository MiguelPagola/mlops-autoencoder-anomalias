"""Datos: lectura de MVTec AD, preprocesado y particiones.

Etapa `prepare` del pipeline:
    data/raw/<category>/...  ->  data/processed/{train,val_normal,val,test}.npz + split.json

Particiones (todas deterministas a partir de `seed`):
    train       imágenes normales para entrenar el autoencoder
    val_normal  normales reservadas: early stopping y umbral por percentil
    val         mitad del test oficial (normales + defectos): umbral F1 y selección de modelo
    test        la otra mitad: SOLO para el informe final (no se toca para decidir nada)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from aeops.config import load_params

IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
SPLITS = ("train", "val_normal", "val", "test")


# --------------------------------------------------------------------------- #
# Preprocesado: la MISMA función se usa en entrenamiento y en producción
# (evita el "training/serving skew").
# --------------------------------------------------------------------------- #
def load_image(path: str | Path) -> np.ndarray:
    """Lee una imagen como uint8 RGB (H, W, 3)."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def preprocess(images, image_size: int) -> np.ndarray:
    """uint8 (N,H,W,3) o lista de imágenes de distinto tamaño -> float32 (N,S,S,3) en [0,1]."""
    import tensorflow as tf  # import diferido: el módulo se puede usar sin TF cargado

    if isinstance(images, np.ndarray) and images.ndim == 3:
        images = images[None]
    out = []
    for img in images:
        x = tf.convert_to_tensor(np.asarray(img), dtype=tf.float32) / 255.0
        x = tf.image.resize(x, (image_size, image_size), antialias=True)
        out.append(tf.clip_by_value(x, 0.0, 1.0).numpy())
    return np.stack(out).astype(np.float32)


def load_mask(path: str | Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None:
        return np.zeros(shape, dtype=bool)
    with Image.open(path) as m:
        return np.asarray(m.convert("L")) > 127


def resize_mask(mask: np.ndarray, image_size: int) -> np.ndarray:
    img = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.asarray(img.resize((image_size, image_size), Image.NEAREST)) > 127


# --------------------------------------------------------------------------- #
# Lectura de la estructura de MVTec AD
# --------------------------------------------------------------------------- #
def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS)


def scan_mvtec(raw_dir: str | Path, category: str) -> tuple[list[Path], list[dict]]:
    root = Path(raw_dir) / category
    if not (root / "train" / "good").is_dir():
        raise FileNotFoundError(
            f"No encuentro {root}/train/good. Descarga la clase '{category}' de MVTec AD "
            "(scripts/descargar_mvtec.py) o genera datos sintéticos "
            "(python -m aeops.synthetic --out data/raw --category <clase>)."
        )
    train_good = _images_in(root / "train" / "good")
    test_items = []
    for defect_dir in sorted(p for p in (root / "test").iterdir() if p.is_dir()):
        defect = defect_dir.name
        for img_path in _images_in(defect_dir):
            mask_path = None
            if defect != "good":
                candidate = root / "ground_truth" / defect / f"{img_path.stem}_mask.png"
                mask_path = candidate if candidate.exists() else None
            test_items.append(
                {"path": img_path, "defect": defect, "label": int(defect != "good"), "mask": mask_path}
            )
    return train_good, test_items


# --------------------------------------------------------------------------- #
# Etapa prepare
# --------------------------------------------------------------------------- #
def _build_split(items: list[dict], image_size: int) -> dict[str, np.ndarray]:
    raw = [load_image(it["path"]) for it in items]
    x = preprocess(raw, image_size)
    masks = np.stack(
        [resize_mask(load_mask(it.get("mask"), img.shape[:2]), image_size) for it, img in zip(items, raw)]
    )
    return {
        "x": x,
        "labels": np.array([it["label"] for it in items], dtype=np.int64),
        "defects": np.array([it["defect"] for it in items]),
        "masks": masks,
        # ruta relativa a la clase, p.ej. "train/good/000.png" o "test/broken_large/003.png"
        "names": np.array(["/".join(Path(it["path"]).parts[-3:]) for it in items]),
    }


def prepare(params: dict) -> dict:
    from sklearn.model_selection import train_test_split  # solo hace falta al preparar datos

    d = params["data"]
    seed = params["seed"]
    # La partición val/test puede fijarse aparte (data.test_seed): así, al repetir un
    # experimento con varias semillas, cambia train/val_normal pero el test es siempre el mismo.
    test_seed = d.get("test_seed", seed)
    train_good, test_items = scan_mvtec(d["raw_dir"], d["category"])

    train_paths, val_normal_paths = train_test_split(
        train_good, test_size=d["val_normal_fraction"], random_state=seed
    )
    defects = [it["defect"] for it in test_items]
    val_items, test_items_final = train_test_split(
        test_items, train_size=d["val_fraction"], random_state=test_seed, stratify=defects
    )

    as_items = lambda paths: [{"path": p, "defect": "good", "label": 0} for p in paths]  # noqa: E731
    splits = {
        "train": as_items(train_paths),
        "val_normal": as_items(val_normal_paths),
        "val": val_items,
        "test": test_items_final,
    }

    out_dir = Path(d["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, items in splits.items():
        arrays = _build_split(items, d["image_size"])
        np.savez(out_dir / f"{name}.npz", **arrays)
        summary[name] = {
            "n": len(items),
            "n_anomalies": int(arrays["labels"].sum()),
            "files": arrays["names"].tolist(),
        }
        print(f"  {name:<11} {len(items):>4} imágenes ({summary[name]['n_anomalies']} anómalas)")
    with open(out_dir / "split.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def load_split(processed_dir: str | Path, split: str) -> dict[str, np.ndarray]:
    with np.load(Path(processed_dir) / f"{split}.npz") as data:
        return {k: data[k] for k in data.files}


def data_fingerprint(processed_dir: str | Path) -> str:
    """Huella (md5) de los datos procesados: identifica la versión exacta de datos usada."""
    h = hashlib.md5()
    for split in SPLITS:
        p = Path(processed_dir) / f"{split}.npz"
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Etapa prepare: MVTec -> data/processed")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--set", nargs="*", default=[], help="sobrescribe params, p.ej. data.image_size=64")
    args = parser.parse_args()
    params = load_params(args.params, args.set)
    print(f"Preparando '{params['data']['category']}' a {params['data']['image_size']}px")
    prepare(params)


if __name__ == "__main__":
    main()
