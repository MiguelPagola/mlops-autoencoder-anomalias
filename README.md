# MLOps en la práctica: del script al modelo en producción

Curso práctico de MLOps (dos sesiones de 2 h). Partimos de un script que entrena un **autoencoder convolucional** (TensorFlow/Keras) para detectar piezas defectuosas en imágenes de **MVTec AD** (clase `bottle`) y lo convertimos, bloque a bloque, en un sistema reproducible, trazable, desplegable y monitorizado.

```
datos (DVC) ─► entrenamiento (MLflow) ─► registro (alias) ─► quality gate (CI) ─► API (FastAPI/Docker) ─► monitorización (deriva)
     ▲                                                                                                          │
     └──────────────────────────────── reentrenamiento con nuevas imágenes normales ◄──────────────────────────┘
```

**Idea del modelo:** el autoencoder solo ve botellas buenas, así que aprende a reconstruir botellas buenas. Donde hay un defecto la reconstrucción falla: el *mapa de error* marca la zona y su máximo es la *puntuación de anomalía*.

## Empieza aquí

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/MiguelPagola/mlops-autoencoder-anomalias)

1. **Haz un fork** de este repositorio (botón *Fork*, arriba a la derecha) y crea un Codespace en tu fork: *Code → Codespaces → Create codespace on main*. Así podrás guardar tus cambios con `git push` y ver tu propia integración continua en *Actions*. El botón de arriba abre un Codespace sobre este repositorio: sirve para echar un vistazo, pero no para guardar tu trabajo.
2. Espera a que termine la instalación (3–5 minutos la primera vez) y comprueba que todo funciona con `pytest -q`.
3. Descarga `mvtec_bottle.zip` del SharePoint del curso, arrástralo al explorador de archivos de VS Code y ejecuta `python scripts/descargar_mvtec.py --archivo mvtec_bottle.zip`.
4. Sigue la **guía del curso**: [docs/Guia_MLOps.pdf](docs/Guia_MLOps.pdf) (también en Word: [docs/Guia_MLOps.docx](docs/Guia_MLOps.docx)).

Cada bloque de la clase tiene una etiqueta de Git (`bloque-0` … `bloque-6`) para ver el código tal y como queda en ese punto, por ejemplo `git checkout bloque-2`. Para volver a la versión final: `git switch main`.

> **Cuota de Codespaces.** El Codespace se paga con la cuota gratuita de tu cuenta de GitHub: 120 horas-núcleo y 15 GB al mes. Este proyecto usa una máquina de 4 núcleos, así que tienes unas 30 horas al mes. **Detén el Codespace** cuando termines cada sesión y **bórralo** al acabar el curso, desde <https://github.com/codespaces>.

## 1. Preparar el entorno (elige una opción)

| Opción | Para quién | Guía |
|---|---|---|
| **GitHub Codespaces** (recomendada) | Cualquiera con cuenta de GitHub. No instala nada; incluye Docker. | [docs/codespaces.md](docs/codespaces.md) |
| **Instalación local** | Portátil con Python 3.11–3.13 (Windows, macOS o Linux). Sin Docker. En Windows: doble clic en `instalar_windows.cmd`. | [docs/instalacion_local.md](docs/instalacion_local.md) |

## 2. Conseguir los datos

Usamos la clase **bottle** de MVTec AD (unos 150 MB):

- **Alumnos del curso:** descarga `mvtec_bottle.zip` del SharePoint del curso.
- **Fuera del curso:** descarga `bottle.tar.xz` de la [web oficial de MVTec](https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads), aceptando su licencia.

Copia el fichero a la carpeta del proyecto y ejecuta:

```bash
python scripts/descargar_mvtec.py --archivo mvtec_bottle.zip     # o bottle.tar.xz  ->  data/raw/bottle/
```

En Codespaces, sube el fichero arrastrándolo desde tu ordenador al explorador de VS Code (ver [docs/codespaces.md](docs/codespaces.md)).

> **Licencia:** MVTec AD es **CC BY-NC-SA 4.0**. Puedes usarla para docencia e investigación, pero **no** con fines comerciales.

¿Sin MVTec a mano? Genera un dataset sintético con la misma estructura (útil para probar todo en 1 minuto):

```bash
python -m aeops.synthetic --out data/raw --category bottle
```

## 3. Estructura

```
params.yaml                 configuración ÚNICA (datos, modelo, entrenamiento, umbral, quality gate)
dvc.yaml                    pipeline: prepare -> train -> evaluate
src/aeops/
  data.py                   lectura de MVTec, preprocesado y particiones (train / val_normal / val / test)
  model.py                  autoencoder y pérdidas (mse, ssim, mse_ssim)
  scoring.py                mapas de anomalía y puntuaciones
  train.py  evaluate.py     etapas del pipeline (registran todo en MLflow)
  sweep.py                  barrido de hiperparámetros
  estudio.py                estudio de arquitecturas con varias semillas (fase de investigación)
  pyfunc_model.py           el modelo desplegable: keras + preprocesado + puntuación + umbral
  register.py  promote.py   registro de modelos, quality gate automático y rollback
  quality.py                comprobación de mínimos (la usa la CI)
  export.py  api.py         exportar el modelo y servirlo con FastAPI
  monitor.py                deriva de datos (KS, PSI, tasa de alarmas)
scripts/                    descarga de datos, interfaz de MLflow, simulación de tráfico
tests/                      pytest (datos sintéticos: no necesitan MVTec ni GPU)
legacy/                     el script de partida (bloque 0)
.devcontainer/              entorno de Codespaces
.github/workflows/ci.yml    integración continua
Dockerfile                  imagen de la API
instalar_windows.cmd        instalador del entorno para Windows (x64 y ARM64)
```

Cada bloque de la clase tiene una **etiqueta de Git**. Para ver qué cambia de un bloque a otro:

```bash
git tag                                          # bloque-0 ... bloque-6
git diff bloque-1 bloque-2 -- src/aeops/train.py # p.ej. qué añade MLflow al entrenamiento
```

## 4. Los bloques, paso a paso

> En Windows (PowerShell) los comandos son los mismos; solo cambia la forma de activar el entorno (ver la guía de instalación).

### Bloque 0 · El punto de partida
```bash
python legacy/entrenar_autoencoder.py
```
Funciona, pero: rutas y números escritos a mano, sin semillas, **umbral elegido con el test**, resultados solo en pantalla, el modelo se guarda sin umbral ni preprocesado. Lee los comentarios `[1]`–`[6]` del script.

### Bloque 1 · Proyecto reproducible
```bash
python -m aeops.data          # prepara las particiones en data/processed/
python -m aeops.train         # entrena (semillas fijas + operaciones deterministas)
python -m aeops.evaluate      # umbral con validación, métricas con test, figuras en reports/
```
- Toda la configuración en `params.yaml`; se puede sobrescribir sin tocar código: `python -m aeops.train --set train.loss=mse`.
- Cuatro particiones: `train` y `val_normal` (solo piezas buenas), `val` (fijar el umbral si hace falta) y `test` (**solo** para el informe final).
- Ejecuta dos veces el entrenamiento: los pesos son idénticos (lo comprueba `tests/test_pipeline.py`).

### Bloque 2 · Seguimiento de experimentos con MLflow
```bash
python scripts/mlflow_ui.py                                      # interfaz en http://localhost:5000
python -m aeops.train && python -m aeops.evaluate                # un run con parámetros, curvas, métricas y figuras
python -m aeops.sweep --grid train.loss=mse,mse_ssim model.latent_dim=32,128 --epochs 20
```
En la interfaz: experimento `autoencoder-bottle` → selecciona los runs del barrido → **Compare**. Cada run guarda el commit de Git y la huella de los datos (`data_fingerprint`).

**Caso práctico: fase de investigación con varias semillas.** Compara tres tamaños del espacio latente entrenando cada uno con 10 semillas. La semilla cambia la partición train/val_normal y la inicialización; el test queda fijo (`data.test_seed`). Los runs se agrupan en MLflow (experimento `estudio-latente`): un run padre por arquitectura y un hijo por semilla.
```bash
python -m aeops.estudio --latent 32 128 512 --seeds 10           # 30 entrenamientos (~3 h con 2 núcleos)
python -m aeops.estudio --latent 32 128 --seeds 3 --epochs 20    # versión corta para clase (~10 min)
python -m aeops.estudio --resumen                                # tabla, figura y comparación pareada
```

### Bloque 3 · Versionado de datos y registro de modelos
```bash
dvc add data/raw/bottle                   # versiona los datos (Git guarda solo bottle.dvc)
dvc remote add -d almacen ../dvc-almacen  # almacén de datos (en la empresa: S3, Azure, NAS...)
dvc push
dvc repro                                 # ejecuta el pipeline; solo repite lo que ha cambiado
dvc dag                                   # dibuja el pipeline
git add -A && git commit -m "Datos v1 + modelo v1"

python -m aeops.register                  # empaqueta (pyfunc) y registra -> alias "candidate"
python -m aeops.register --alias production   # promoción MANUAL (en el bloque 4 se automatiza)
```
Cambia un parámetro (p. ej. `model.latent_dim`) y vuelve a lanzar `dvc repro`: solo se repiten `train` y `evaluate`. Compara con `dvc params diff` y `dvc metrics diff`.

### Bloque 4 · Tests, quality gate y CI
```bash
pytest                         # tests de datos, modelo, pipeline y servicio
python -m aeops.quality        # ¿supera las métricas mínimas de params.yaml?
python -m aeops.promote        # candidate -> production solo si pasa el gate y no es peor que el actual
python -m aeops.promote --rollback
```
Al hacer `git push`, GitHub Actions ejecuta los tests y el quality gate sobre `reports/metrics.json` (pestaña **Actions**). Prueba a empeorar el modelo (p. ej. `train.epochs: 2`), `dvc repro`, commit y push: la CI se pone en rojo.

### Bloque 5 · Despliegue
```bash
python -m aeops.export                                   # production -> serving_model/
uvicorn aeops.api:app --host 0.0.0.0 --port 8000         # documentación en http://localhost:8000/docs
curl -F "file=@data/raw/bottle/test/broken_large/000.png" http://localhost:8000/predict
curl -F "file=@data/raw/bottle/test/broken_large/000.png" http://localhost:8000/predict/heatmap -o mapa.png
```
Con Docker (Codespaces):
```bash
docker build -t aeops-api .
docker run --rm -p 8000:8000 -v "$PWD/logs:/app/logs" aeops-api
```

### Bloque 6 · Monitorización y deriva
Con la API en marcha, en otra terminal:
```bash
python scripts/simular_trafico.py --n 30                  # tráfico normal
python -m aeops.monitor --window 30                       # -> sin deriva
python scripts/simular_trafico.py --n 30 --brillo 0.7     # la cámara pierde un 30 % de luz
python -m aeops.monitor --window 30                       # -> DERIVA DE DATOS (todas las piezas dan alarma)
python -m aeops.monitor --simulate desenfoque=10          # sin API: la óptica se ensucia
```
El desenfoque es el caso traicionero: las piezas buenas siguen pareciendo normales, sin alarmas, pero el modelo empieza a dejar pasar defectos (en `bottle`, el recall baja del 87 % al 73 %). Solo lo detecta la vigilancia de la **entrada** (nitidez y contraste). El monitor exige que el cambio sea significativo (test KS) **y** relevante (desplazamiento de la media ≥ 2 desviaciones típicas).

Reentrenamiento con nuevas imágenes normales:
```bash
python scripts/generar_normales_nuevas.py --brillo 0.7
dvc add data/raw/bottle && dvc repro && python -m aeops.register && python -m aeops.promote
```

## 5. Ejercicios propuestos

Cada ejercicio es un experimento: cambia un valor de `params.yaml` (o usa `--set`), ejecuta `dvc repro` y compara en MLflow con `dvc metrics diff`.

1. **BatchNorm.** Pon `model.batch_norm: true`. Mira la curva `val_loss` en MLflow. ¿Por qué se vuelve tan inestable con solo 32 imágenes de validación? ¿Qué le pasa a la parada temprana?
2. **Aumento de datos.** Pon `train.augment: true`. ¿Por qué empeora? Pista: mira de dónde viene la luz en las fotos.
3. **Umbral.** Cambia `threshold.method` a `percentile`. ¿Qué pasa con el F1 de test? ¿Por qué un umbral que solo mira piezas buenas es frágil cuando hay pocas?
4. **Puntuación.** Prueba `score.map: ssim` y `score.reduction: mean`. ¿Por qué la media diluye los defectos pequeños?
5. **Cuello de botella.** Sube `model.latent_dim` a 1024. ¿Mejora la reconstrucción? ¿Y la detección? Pista: el autoencoder empieza a copiar también los defectos.
6. **Servicio.** Añade un test que falle si la latencia de `/predict` supera 500 ms.
7. **Vuestro caso.** En vuestro proyecto, ¿qué serían las particiones, la referencia de monitorización y el quality gate?

## Créditos

- Datos: P. Bergmann et al., *MVTec AD — A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019. Licencia CC BY-NC-SA 4.0.
- Herramientas: TensorFlow/Keras, MLflow, DVC, FastAPI, pytest, GitHub Actions, Docker.
