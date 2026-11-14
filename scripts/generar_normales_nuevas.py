"""Reentrenamiento (bloque 6): añade imágenes normales tomadas en las NUEVAS condiciones.

En una planta real serían fotos nuevas de piezas buenas con la nueva cámara o
iluminación, revisadas por un operario. Aquí las simulamos aplicando la misma
perturbación que provocó la deriva a una parte de train/good.

    python scripts/generar_normales_nuevas.py --brillo 0.7 --fraccion 0.5
    dvc add data/raw/bottle        # nueva versión de los datos
    dvc repro                      # reentrena y evalúa
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aeops.config import load_params  # noqa: E402
from aeops.data import load_image  # noqa: E402
from aeops.monitor import perturb  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Añade normales con las nuevas condiciones a train/good")
    parser.add_argument("--brillo", type=float, default=1.0)
    parser.add_argument("--desenfoque", type=float, default=0.0)
    parser.add_argument("--ruido", type=float, default=0.0)
    parser.add_argument("--fraccion", type=float, default=0.5, help="fracción de train/good a duplicar perturbada")
    parser.add_argument("--params", default="params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)
    folder = Path(params["data"]["raw_dir"]) / params["data"]["category"] / "train" / "good"
    originals = sorted(p for p in folder.glob("*.png") if not p.name.startswith("nueva_"))
    rng = np.random.default_rng(params["seed"])
    chosen = rng.choice(originals, size=int(len(originals) * args.fraccion), replace=False)
    for path in chosen:
        img = perturb(load_image(path), args.brillo, args.desenfoque, args.ruido, rng)
        Image.fromarray(img).save(folder / f"nueva_{path.name}")
    print(f"Añadidas {len(chosen)} imágenes normales nuevas en {folder}/ (prefijo 'nueva_')")
    print("Siguiente paso: dvc add " + str(folder.parents[1]) + "  &&  dvc repro")


if __name__ == "__main__":
    main()
