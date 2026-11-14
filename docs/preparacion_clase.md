# Preparación de la clase y guion de la demo (profesor)

## Antes de clase (una vez)

0. **Datos para los alumnos:** sube `mvtec_bottle.zip` al SharePoint del curso. Está en Documentos e incluye `license.txt` (CC BY-NC-SA: hay que citar y no se permite uso comercial). Contiene exactamente los mismos ficheros que tu `data/raw/bottle`. Así, cuando un alumno haga `dvc add data/raw/bottle`, obtendrá el mismo `bottle.dvc` que tú, porque DVC calcula el hash a partir del contenido. Es una buena forma de enseñar que la versión de los datos es comprobable.
1. **Publicar el repositorio en GitHub** (con las etiquetas `bloque-0` … `bloque-6`):
   ```bash
   git remote add origin https://github.com/<usuario>/mlops-autoencoder-anomalias.git
   git push -u origin main --tags
   ```
   Para que los alumnos puedan hacer *fork*, el repositorio debe ser público o estar en una organización a la que tengan acceso.
2. **Crear tu Codespace** y comprobar que `pytest` pasa y que `docker --version` responde.
3. **Ejecución de referencia con MVTec real, en Codespaces** (≈5–10 min). Hazla en el mismo entorno que usarán los alumnos, para que sus resultados coincidan con los tuyos. En tu portátil Windows ARM, el mismo código da otros números (AUROC 0,966 frente a 0,919) porque la plataforma redondea distinto:
   ```bash
   dvc add data/raw/bottle && dvc remote add -d almacen ../dvc-almacen && dvc push
   dvc repro
   cat reports/metrics.json
   ```
   Con la configuración por defecto se obtiene en test: AUROC ≈ 0,92, F1 ≈ 0,88, precisión ≈ 0,96 y recall ≈ 0,81. El *quality gate* (AUROC 0,85 y F1 0,75) ya está calibrado con estos valores. Después: `git add -A && git commit -m "Datos v1 + modelo v1" && git push`, y comprueba que la CI sale en verde.
4. **Dejar MLflow con contenido**: un barrido completo (`python -m aeops.sweep --epochs 30`), el modelo registrado y en producción (`python -m aeops.register && python -m aeops.promote`) y exportado (`python -m aeops.export`).
5. **Plan B en el portátil**: la misma secuencia siguiendo `docs/instalacion_local.md` (en Windows, `instalar_windows.cmd`), sin Docker. En un portátil Windows ARM, TensorFlow funciona emulado (Python x64) y entrena más despacio: precalcula los modelos. Copia `mlflow.db`, `mlruns/` y `data/raw/bottle` del Codespace (o repite los pasos) para no depender de la wifi.

## El día de la clase

- Abre el Codespace **10 minutos antes**: si estaba parado tarda en arrancar.
- Ten tres terminales: **T1** interfaz de MLflow, **T2** API, **T3** comandos.
- En directo entrena solo **2–3 épocas** (`--set train.epochs=3`). Las ejecuciones completas ya están en MLflow.

## Guion por bloques (120 min)

| Bloque | Min | Qué enseñar | Comandos clave |
|---|---|---|---|
| 0 · Motivación | 10 | El modelo es una parte pequeña del sistema. Recorre los problemas `[1]`–`[6]` del script inicial. | `legacy/entrenar_autoencoder.py` (solo leerlo) |
| 1 · Reproducible | 15 | `params.yaml`, las particiones (¿por qué cuatro?), semillas y operaciones deterministas, entorno fijado (`requirements.txt`, `devcontainer.json`). | `git diff bloque-0 bloque-1 --stat` · `python -m aeops.train --set train.epochs=3` |
| 2 · MLflow | 25 | Qué añade MLflow a `train.py`. Un run con parámetros, curvas, figuras y linaje (`git_commit`, `data_fingerprint`). Comparar los runs del barrido. | `git diff bloque-1 bloque-2 -- src/aeops/train.py` · T1: `python scripts/mlflow_ui.py` |
| 3 · DVC y registro | 15 | `bottle.dvc` frente a los datos; `dvc repro` solo repite lo que cambia; el modelo `pyfunc` (¡no es solo el `.keras`!); alias `candidate` y `production`. | `dvc dag` · cambia `model.latent_dim` → `dvc repro` → `dvc params diff` / `dvc metrics diff` · `python -m aeops.register` |
| 4 · Tests y CI | 15 | Qué se testea en ML (datos, forma, reproducibilidad, servicio). El *quality gate* y la promoción con rollback. CI en rojo con un modelo peor. | `pytest` · `python -m aeops.promote` · pestaña *Actions* |
| 5 · Despliegue | 20 | Exportar → API → `/docs` → petición y mapa de calor → contenedor. La latencia. | `python -m aeops.export` · T2: `uvicorn …` · `docker build/run` |
| 6 · Monitorización | 15 | Tráfico normal frente a deriva (brillo). Deriva frente a anomalía real. Bucle de reentrenamiento. | `scripts/simular_trafico.py` · `python -m aeops.monitor` |
| 7 · Cierre | 5 | Checklist de madurez; siguientes pasos (orquestación, *feature store*, despliegue en el borde); cómo trasladarlo a su proyecto. | — |

## Mensajes clave por bloque

- **1:** si no puedes repetir un resultado, no puedes mejorarlo ni auditarlo. Y el *test* se toca una sola vez.
- **2:** un experimento que no está registrado no existe. El linaje responde a la pregunta *¿de dónde salió este modelo?*
- **3:** en detección de anomalías, el modelo depende directamente de los datos normales que vio. Si cambias los datos, cambias el modelo.
- **4:** los tests de ML comprueban también datos y métricas, no solo código. Una máquina decide si un modelo puede pasar a producción.
- **5:** el preprocesado y el umbral viajan con el modelo. Si no, hay *training/serving skew*.
- **6:** con un 30 % más o menos de luz, todas las piezas buenas dan alarma. El desenfoque es el caso traicionero: no salta ninguna alarma, pero el recall de defectos baja del 87 % al 73 %, y solo lo delata la vigilancia de la entrada (nitidez, ~10 σ). Además, significativo no es lo mismo que relevante: las fotos de test sin tocar ya difieren de las de entrenamiento (p < 0,001), pero solo 1,5 σ.

## Historia real para contar en clase (bloque 2)

La primera ejecución con MVTec real dio AUROC 0,75 y **F1 0,06**. El seguimiento de experimentos permitió encontrar tres causas, una por una:

1. **BatchNorm con pocos datos:** la `val_loss` daba saltos (de 0,09 a 0,49). La parada temprana cortó en la época 15 y restauró un modelo de la época 7 que apenas había aprendido. Sin BatchNorm, la validación acompaña al entrenamiento.
2. **Aumento de datos que no respeta el dominio:** las rotaciones cambian la dirección de la luz, que en las fotos de MVTec es fija. AUROC de test: 0,92 sin aumento frente a 0,87 con aumento.
3. **Umbral frágil:** con 32 imágenes normales de referencia, el percentil 99 equivale al máximo. Una sola pieza buena atípica sube el umbral por encima de casi todos los defectos. Con el umbral F1 en validación, el F1 pasa de 0,72 a 0,88.

La configuración final se eligió con **validación**, no con test. Cada cambio queda registrado en MLflow y en Git: es el argumento del bloque 2 contado con datos reales.

## Notas técnicas

- **Docker:** está probado el entorno de servicio (`requirements-serving.txt` con `tensorflow-cpu` y `mlflow-skinny`). La imagen ocupa unos 2 GB por TensorFlow.
- **DVC:** no ejecutes `dvc checkout` con salidas modificadas sin guardar. DVC aborta a mitad y puede dejar carpetas borradas (se recuperan con `dvc checkout <fichero>.dvc`).
- **Monitorización:** la referencia (puntuaciones y estadísticos de `val_normal`) viaja **dentro** del modelo registrado, así que cada versión trae su propia referencia.
