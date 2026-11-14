# Imagen de la API de inferencia.
#   python -m aeops.export                      # 1) exporta el modelo de producción a serving_model/
#   docker build -t aeops-api .                 # 2) construye la imagen
#   docker run -p 8000:8000 -v "$PWD/logs:/app/logs" aeops-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    MODEL_URI=/app/serving_model \
    PREDICTIONS_LOG=/app/logs/predictions.jsonl

WORKDIR /app

# Primero las dependencias: esta capa se cachea mientras requirements-serving.txt no cambie
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

# Después el código y el modelo
COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir --no-deps .
COPY serving_model/ serving_model/

# No ejecutar como root
RUN useradd --create-home --uid 1000 app && mkdir -p /app/logs && chown -R app /app/logs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "aeops.api:app", "--host", "0.0.0.0", "--port", "8000"]
