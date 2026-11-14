"""Utilidades de MLflow: dónde se guardan los experimentos y linaje (código + datos)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import mlflow
import yaml

from aeops.data import data_fingerprint

# Sin barras de progreso al subir/descargar artefactos (salida más limpia en clase)
os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")


def setup_mlflow(params: dict) -> None:
    """Usa MLFLOW_TRACKING_URI si está definida; si no, la de params.yaml (SQLite local)."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"])
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(params["mlflow"]["experiment"])


def _git(*args: str) -> str | None:
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def dvc_data_md5(params: dict) -> str | None:
    """md5 que DVC asigna a data/raw/<category> (si los datos están versionados con `dvc add`)."""
    dvc_file = Path(params["data"]["raw_dir"]) / f"{params['data']['category']}.dvc"
    if not dvc_file.exists():
        return None
    meta = yaml.safe_load(dvc_file.read_text(encoding="utf-8"))
    return meta["outs"][0].get("md5")


def lineage_tags(params: dict) -> dict[str, str]:
    """Qué código y qué datos han producido este modelo."""
    tags = {
        "git_commit": _git("rev-parse", "HEAD") or "sin-git",
        "git_dirty": str(bool(_git("status", "--porcelain"))),
        "data_category": params["data"]["category"],
        "data_fingerprint": data_fingerprint(params["data"]["processed_dir"]),
    }
    md5 = dvc_data_md5(params)
    if md5:
        tags["dvc_data_md5"] = md5
    return tags
