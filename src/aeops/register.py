"""Empaqueta el modelo (pyfunc) y lo registra en el Model Registry de MLflow.

    python -m aeops.register                       # nueva versión con alias "candidate"
    python -m aeops.register --alias production    # promoción MANUAL (en el bloque 4 se automatiza)

Cada versión registrada queda enlazada a su run: parámetros, métricas, commit
de Git y versión de los datos (linaje).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import keras
import mlflow
import numpy as np
import pandas as pd
import PIL
import scipy
import tensorflow as tf
import yaml
from mlflow.models.signature import ModelSignature
from mlflow.types.schema import ColSpec, Schema, TensorSpec

import aeops
from aeops.config import load_params
from aeops.tracking import setup_mlflow
from aeops.train import MODEL_FILE

SIGNATURE = ModelSignature(
    # lote de imágenes RGB uint8 de cualquier tamaño (el preprocesado va DENTRO del modelo)
    inputs=Schema([TensorSpec(np.dtype(np.uint8), (-1, -1, -1, 3))]),
    outputs=Schema([ColSpec("double", "score"), ColSpec("boolean", "is_anomaly"), ColSpec("double", "threshold")]),
)


def pip_requirements() -> list[str]:
    """Versiones exactas con las que se ha creado el modelo (las usa MLflow al servirlo)."""
    return [
        f"mlflow=={mlflow.__version__}",
        f"tensorflow=={tf.__version__}",
        f"keras=={keras.__version__}",
        f"numpy=={np.__version__}",
        f"pandas=={pd.__version__}",
        f"scipy=={scipy.__version__}",
        f"pillow=={PIL.__version__}",
        f"pyyaml=={yaml.__version__}",
    ]


def register(params: dict, model_dir: str | Path = "models", alias: str = "candidate") -> dict:
    model_dir = Path(model_dir)
    name = params["mlflow"]["registered_model"]
    run_id = (model_dir / "run_id.txt").read_text().strip()
    example = np.random.default_rng(0).integers(0, 255, (1, 64, 64, 3), dtype=np.uint8)

    setup_mlflow(params)
    with mlflow.start_run(run_id=run_id):
        info = mlflow.pyfunc.log_model(
            name="detector",
            python_model=str(Path(aeops.__file__).parent / "pyfunc_model.py"),  # models-from-code
            artifacts={
                "keras_model": str(model_dir / MODEL_FILE),
                "config": str(model_dir / "threshold.json"),
                "reference": str(model_dir / "reference.json"),
            },
            code_paths=[str(Path(aeops.__file__).parent)],  # el paquete aeops viaja con el modelo
            signature=SIGNATURE,
            input_example=example,
            pip_requirements=pip_requirements(),
            registered_model_name=name,
        )

    client = mlflow.MlflowClient()
    version = str(info.registered_model_version)
    run = client.get_run(run_id)
    for key in ("test_image_auroc", "test_f1", "threshold"):
        if key in run.data.metrics:
            client.set_model_version_tag(name, version, key, str(run.data.metrics[key]))
    for key in ("git_commit", "data_fingerprint", "dvc_data_md5"):
        if key in run.data.tags:
            client.set_model_version_tag(name, version, key, run.data.tags[key])
    client.set_registered_model_alias(name, alias, version)

    result = {"model": name, "version": version, "alias": alias, "run_id": run_id, "uri": f"models:/{name}@{alias}"}
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Registra el modelo en MLflow")
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--alias", default="candidate")
    args = parser.parse_args()
    register(load_params(args.params), args.model_dir, args.alias)


if __name__ == "__main__":
    main()
