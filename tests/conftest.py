"""Fixtures compartidas: un mini-dataset sintético y un modelo diminuto.

Los tests NO necesitan MVTec ni GPU: generan datos sintéticos con la misma
estructura y entrenan 2 épocas a 32x32 px (segundos en CPU).
"""
from __future__ import annotations

import os
from pathlib import Path

import mlflow
import pytest

from aeops.config import load_params
from aeops.synthetic import generate

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def params(tmp_path_factory) -> dict:
    os.environ.pop("MLFLOW_TRACKING_URI", None)
    tmp = tmp_path_factory.mktemp("aeops")
    generate(tmp / "raw", category="toy", n_train=24, n_test_good=6, n_per_defect=4, size=64, seed=1)
    # experimento de MLflow aislado: base de datos y artefactos en una carpeta temporal
    tracking_uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.create_experiment("tests", artifact_location=(tmp / "artefactos").as_uri())
    return load_params(
        REPO / "params.yaml",
        overrides={
            "data.category": "toy",
            "data.raw_dir": str(tmp / "raw"),
            "data.processed_dir": str(tmp / "processed"),
            "data.image_size": 32,
            "model.base_filters": 8,
            "model.depth": 2,
            "model.latent_dim": 16,
            "train.epochs": 2,
            "train.batch_size": 8,
            "mlflow.tracking_uri": tracking_uri,
            "mlflow.experiment": "tests",
            "mlflow.registered_model": "aeops-test",
        },
    )


@pytest.fixture(scope="session")
def prepared(params) -> dict:
    from aeops.data import prepare

    return prepare(params)


@pytest.fixture(scope="session")
def trained(params, prepared, tmp_path_factory) -> dict:
    from aeops.evaluate import evaluate
    from aeops.train import train

    out = tmp_path_factory.mktemp("run")
    result = train(params, out_dir=out / "models")
    metrics = evaluate(params, model_dir=out / "models", report_dir=out / "reports")
    return {"model_dir": out / "models", "report_dir": out / "reports", "metrics": metrics, **result}
