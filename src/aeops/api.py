"""API de inferencia con FastAPI.

    # modelo exportado (python -m aeops.export) o directamente desde el registro de MLflow
    uvicorn aeops.api:app --host 0.0.0.0 --port 8000

Variables de entorno:
    MODEL_URI         carpeta exportada o URI de MLflow (por defecto: serving_model/ si existe,
                      si no models:/<registered_model>@production)
    PREDICTIONS_LOG   fichero donde se registra cada predicción (por defecto logs/predictions.jsonl)

Documentación interactiva: http://localhost:8000/docs
"""
from __future__ import annotations

import io
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse, Response
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from aeops.scoring import input_stats

STATE: dict = {}


def _default_model_uri() -> str:
    if Path("serving_model/MLmodel").exists():
        return "serving_model"
    name = "aeops-bottle"
    if Path("params.yaml").exists():
        from aeops.config import load_params

        params = load_params("params.yaml")
        name = params["mlflow"]["registered_model"]
        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", params["mlflow"]["tracking_uri"]))
    return f"models:/{name}@production"


def load_model(uri: str | None = None) -> None:
    uri = uri or os.environ.get("MODEL_URI") or _default_model_uri()
    model = mlflow.pyfunc.load_model(uri)
    info_file = Path(uri) / "model_info.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {"uri": uri}
    STATE.update(model=model, detector=model.unwrap_python_model(), info=info, uri=uri)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if "model" not in STATE:
        load_model()
    yield


app = FastAPI(
    title="Detector de anomalías (autoencoder)",
    description="Clase práctica de MLOps: sube una imagen y obtén su puntuación de anomalía.",
    version="1.0.0",
    lifespan=lifespan,
)


class Prediction(BaseModel):
    filename: str
    score: float
    is_anomaly: bool
    threshold: float
    latency_ms: float
    model_version: str


def _read_image(data: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(data)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="El fichero no es una imagen válida") from exc


def _log_prediction(record: dict) -> None:
    path = Path(os.environ.get("PREDICTIONS_LOG", "logs/predictions.jsonl"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["info"], "threshold": STATE["detector"].threshold}


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...)):
    image = _read_image(await file.read())
    t0 = time.perf_counter()
    result = STATE["model"].predict(image[None])  # pyfunc: valida la firma y preprocesa dentro
    latency_ms = (time.perf_counter() - t0) * 1000

    pred = Prediction(
        filename=file.filename or "imagen",
        score=float(result["score"].iloc[0]),
        is_anomaly=bool(result["is_anomaly"].iloc[0]),
        threshold=float(result["threshold"].iloc[0]),
        latency_ms=round(latency_ms, 1),
        model_version=str(STATE["info"].get("version", STATE["uri"])),
    )
    stats = input_stats(STATE["detector"]._preprocess(image))
    _log_prediction(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **pred.model_dump(),
            **{k: v[0] for k, v in stats.items()},
        }
    )
    return pred


@app.post("/predict/heatmap", responses={200: {"content": {"image/png": {}}}}, response_class=Response)
async def predict_heatmap(file: UploadFile = File(...)):
    """Devuelve un PNG: imagen de entrada | mapa de anomalía superpuesto (rojo = por encima del umbral)."""
    import matplotlib

    image = _read_image(await file.read())
    out = STATE["detector"].explain(image)
    x, amap = out["x"][0], out["maps"][0]
    heat = matplotlib.colormaps["jet"](np.clip(amap / STATE["detector"].threshold, 0, 1))[..., :3]
    overlay = 0.55 * x + 0.45 * heat
    panel = np.concatenate([x, overlay], axis=1)
    png = Image.fromarray((np.clip(panel, 0, 1) * 255).astype(np.uint8)).resize(
        (panel.shape[1] * 2, panel.shape[0] * 2), Image.NEAREST
    )
    buf = io.BytesIO()
    png.save(buf, format="PNG")
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"X-Anomaly-Score": f"{out['scores'][0]:.4f}", "X-Is-Anomaly": str(bool(out["scores"][0] > STATE["detector"].threshold))},
    )
