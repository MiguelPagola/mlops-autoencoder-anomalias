"""Arranca la interfaz web de MLflow con la configuración adecuada (portátil o Codespaces).

    python scripts/mlflow_ui.py                # http://localhost:5000
    python scripts/mlflow_ui.py --port 5001    # si el 5000 está ocupado (macOS: AirPlay)

En Codespaces el navegador llega a través de https://<codespace>-5000.app.github.dev,
así que hay que autorizar ese dominio (MLflow 3 bloquea por defecto hosts desconocidos).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import yaml

parser = argparse.ArgumentParser(description="Interfaz web de MLflow")
parser.add_argument("--port", type=int, default=5000)
args = parser.parse_args()

with open("params.yaml", encoding="utf-8") as f:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", yaml.safe_load(f)["mlflow"]["tracking_uri"])

cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", tracking_uri, "--port", str(args.port)]
if os.environ.get("CODESPACES") == "true":
    cmd += [
        "--host", "0.0.0.0",
        "--allowed-hosts", "localhost:*,127.0.0.1:*,*.app.github.dev",
        "--cors-allowed-origins", "https://*.app.github.dev",
    ]
print(" ".join(cmd))
try:
    subprocess.run(cmd, check=False)
except KeyboardInterrupt:
    pass
