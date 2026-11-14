"""Envía imágenes a la API como si llegaran de la línea de producción.

    # tráfico "normal": piezas buenas sin cambios
    python scripts/simular_trafico.py --n 30

    # la cámara pierde luz -> deriva
    python scripts/simular_trafico.py --n 30 --brillo 0.7

    # se cuela un 20 % de piezas defectuosas (no es deriva: son anomalías reales)
    python scripts/simular_trafico.py --n 30 --defectos 0.2

Después: python -m aeops.monitor --window 30
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aeops.config import load_params  # noqa: E402
from aeops.data import load_image  # noqa: E402
from aeops.monitor import perturb  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Simula tráfico de producción contra la API")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--brillo", type=float, default=1.0)
    parser.add_argument("--desenfoque", type=float, default=0.0)
    parser.add_argument("--ruido", type=float, default=0.0)
    parser.add_argument("--defectos", type=float, default=0.0, help="fracción de piezas defectuosas")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    params = load_params(args.params)
    root = Path(params["data"]["raw_dir"]) / params["data"]["category"] / "test"
    good = sorted((root / "good").glob("*.png"))
    defective = sorted(p for d in root.iterdir() if d.is_dir() and d.name != "good" for p in d.glob("*.png"))
    rng = np.random.default_rng(args.seed)

    n_alarms = 0
    for i in range(args.n):
        pool = defective if rng.random() < args.defectos else good
        path = pool[rng.integers(len(pool))]
        img = perturb(load_image(path), args.brillo, args.desenfoque, args.ruido, rng)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        resp = requests.post(f"{args.url}/predict", files={"file": (f"{path.parent.name}_{path.name}", buf.getvalue(), "image/png")}, timeout=60)
        resp.raise_for_status()
        r = resp.json()
        n_alarms += r["is_anomaly"]
        flag = "ANOMALÍA" if r["is_anomaly"] else "ok"
        print(f"{i + 1:>3}  {r['filename']:<28} score={r['score']:.4f}  {flag:<8} {r['latency_ms']:.0f} ms")
    print(f"\n{n_alarms}/{args.n} imágenes marcadas como anómalas")


if __name__ == "__main__":
    main()
