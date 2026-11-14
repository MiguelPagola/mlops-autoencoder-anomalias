"""Tests del modelo empaquetado (pyfunc) y de la API."""
import io

import mlflow
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from aeops.register import register


@pytest.fixture(scope="module")
def registered(params, trained):
    return register(params, model_dir=trained["model_dir"], alias="production")


@pytest.fixture(scope="module")
def client(registered, params, tmp_path_factory):
    import os

    from aeops import api

    os.environ["PREDICTIONS_LOG"] = str(tmp_path_factory.mktemp("logs") / "predictions.jsonl")
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    api.load_model(registered["uri"])
    return TestClient(api.app)


def _png(size=(90, 70), value=None) -> bytes:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (*size, 3), dtype=np.uint8) if value is None else np.full((*size, 3), value, np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_pyfunc_accepts_any_image_size(registered, params):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    model = mlflow.pyfunc.load_model(registered["uri"])
    for shape in [(1, 64, 64, 3), (2, 100, 150, 3)]:
        out = model.predict(np.random.default_rng(0).integers(0, 256, shape, dtype=np.uint8))
        assert list(out.columns) == ["score", "is_anomaly", "threshold"]
        assert len(out) == shape[0]


def test_registered_version_has_lineage(registered, params):
    client = mlflow.MlflowClient(params["mlflow"]["tracking_uri"])
    version = client.get_model_version(registered["model"], registered["version"])
    assert "git_commit" in version.tags and "data_fingerprint" in version.tags


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict(client):
    r = client.post("/predict", files={"file": ("pieza.png", _png(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"score", "is_anomaly", "threshold", "latency_ms", "model_version"}
    assert body["is_anomaly"] == (body["score"] > body["threshold"])


def test_predict_rejects_non_images(client):
    r = client.post("/predict", files={"file": ("nota.txt", b"esto no es una imagen", "text/plain")})
    assert r.status_code == 400


def test_heatmap_returns_png(client):
    r = client.post("/predict/heatmap", files={"file": ("pieza.png", _png(), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert "x-anomaly-score" in r.headers
