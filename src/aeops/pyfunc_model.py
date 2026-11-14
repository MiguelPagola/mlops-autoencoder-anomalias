"""El "modelo" que se despliega NO es solo el fichero .keras.

Para decidir si una imagen es anómala hacen falta cuatro piezas que deben
viajar SIEMPRE juntas y con la misma versión:

    1. el autoencoder entrenado (.keras)
    2. el preprocesado (tamaño de imagen, normalización)      -> aeops.data.preprocess
    3. cómo se puntúa (tipo de mapa, suavizado, reducción)     -> aeops.scoring
    4. el umbral

Este envoltorio `pyfunc` de MLflow las empaqueta en un único artefacto que se
carga igual en un notebook, en la API o en un contenedor:

    model = mlflow.pyfunc.load_model("models:/aeops-bottle@production")
    model.predict(imagenes_uint8)   # -> DataFrame con score / is_anomaly / threshold
"""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd


class AnomalyDetector(mlflow.pyfunc.PythonModel):
    # La firma (entrada/salida) se declara explícitamente al registrar el modelo (register.py),
    # así que desactivamos la validación por anotaciones de tipo de MLflow.
    _skip_type_hint_validation = True

    def load_context(self, context) -> None:
        import keras

        self.model = keras.models.load_model(context.artifacts["keras_model"], compile=False)
        with open(context.artifacts["config"], encoding="utf-8") as f:
            self.config = json.load(f)
        self.reference = None
        if "reference" in context.artifacts:
            with open(context.artifacts["reference"], encoding="utf-8") as f:
                self.reference = json.load(f)

    @property
    def threshold(self) -> float:
        return float(self.config["threshold"])

    def _preprocess(self, model_input) -> np.ndarray:
        from aeops.data import preprocess

        images = np.asarray(model_input)
        if images.ndim == 3:
            images = images[None]
        return preprocess(images, self.config["image_size"])

    def explain(self, model_input) -> dict[str, np.ndarray]:
        """Entrada preprocesada, reconstrucción, mapas y puntuaciones (para mapas de calor)."""
        from aeops.scoring import score_images

        x = self._preprocess(model_input)
        recon, maps, scores = score_images(self.model, x, self.config["score"])
        return {"x": x, "reconstruction": recon, "maps": maps, "scores": scores}

    def predict(self, context, model_input, params=None) -> pd.DataFrame:
        scores = self.explain(model_input)["scores"]
        return pd.DataFrame(
            {
                "score": scores.astype(float),
                "is_anomaly": scores > self.threshold,
                "threshold": self.threshold,
            }
        )


# "Models from code": MLflow guarda ESTE FICHERO (no un pickle del objeto) y lo ejecuta
# al cargar el modelo. Es la forma recomendada en MLflow 3: más legible y más segura.
mlflow.models.set_model(AnomalyDetector())
