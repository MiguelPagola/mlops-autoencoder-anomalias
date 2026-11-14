"""Exporta la versión de producción a una carpeta autocontenida (para la API / Docker).

    python -m aeops.export                       # models:/aeops-bottle@production -> serving_model/

La carpeta contiene el modelo pyfunc completo (keras + umbral + código + requisitos)
y un model_info.json con nombre, versión y run de origen.
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from aeops.config import load_params
from aeops.tracking import setup_mlflow


def export(params: dict, alias: str = "production", out_dir: str | Path = "serving_model") -> Path:
    setup_mlflow(params)
    name = params["mlflow"]["registered_model"]
    client = mlflow.MlflowClient()
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException:
        raise SystemExit(
            f"No hay ninguna versión de '{name}' con alias '{alias}'.\n"
            "Registra y promociona antes:  python -m aeops.register  &&  python -m aeops.promote"
        ) from None

    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{name}@{alias}", dst_path=str(out_dir))

    info = {
        "name": name,
        "version": version.version,
        "alias": alias,
        "run_id": version.run_id,
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2))
    print(f"Modelo {name} v{version.version} (@{alias}) exportado en {out_dir}/")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta un modelo registrado a una carpeta")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--alias", default="production")
    parser.add_argument("--out", default="serving_model")
    args = parser.parse_args()
    export(load_params(args.params), args.alias, args.out)


if __name__ == "__main__":
    main()
