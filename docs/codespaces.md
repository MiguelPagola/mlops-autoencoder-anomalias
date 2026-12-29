# Opción A · GitHub Codespaces (recomendada)

Un Codespace es una máquina Linux en la nube con VS Code en el navegador. El entorno se define en `.devcontainer/devcontainer.json`: Python 3.12, TensorFlow, MLflow, DVC, FastAPI y Docker. Todos trabajamos con **exactamente el mismo entorno**.

## Coste

Las cuentas personales gratuitas de GitHub incluyen cada mes **120 horas-núcleo y 15 GB de almacenamiento** de Codespaces. Este proyecto usa una máquina de **4 núcleos**, así que tienes unas **30 horas al mes**: de sobra para la práctica.

- Un Codespace parado no consume horas de cálculo, pero sí almacenamiento. Cuando termines la práctica, **bórralo** desde <https://github.com/codespaces>.
- Por defecto se detiene tras un rato de inactividad. Puedes alargar ese tiempo en *GitHub → Settings → Codespaces → Default idle timeout*.

## Pasos

1. **Haz tu propia copia del repositorio** con el botón **Fork** (arriba a la derecha en GitHub). Así podrás hacer `git push` y ver tu CI en la pestaña *Actions*. En tu fork, entra en *Actions* y pulsa *"I understand my workflows, go ahead and enable them"*.
2. En tu fork: **Code → Codespaces → Create codespace on main**.
3. Espera a que termine `postCreateCommand` (unos 3–5 minutos la primera vez: instala TensorFlow, MLflow, DVC…). Sabrás que ha acabado cuando la terminal quede libre.
4. Comprueba la instalación:
   ```bash
   python -c "import tensorflow as tf, mlflow, dvc; print(tf.__version__, mlflow.__version__)"
   pytest -q            # deben pasar todos los tests
   docker --version
   ```
5. **Sube los datos.** Descarga `mvtec_bottle.zip` del SharePoint del curso a tu ordenador. Arrástralo al explorador de archivos de VS Code (panel izquierdo, raíz del proyecto); con 150 MB tarda un minuto. Después ejecuta:
   ```bash
   python scripts/descargar_mvtec.py --archivo mvtec_bottle.zip && rm mvtec_bottle.zip
   ```
   Fuera del curso, usa `bottle.tar.xz` de la web oficial de MVTec. Sin datos reales, `python -m aeops.synthetic --out data/raw --category bottle`.

## Puertos: MLflow y la API

El Codespace redirige los puertos a una URL `https://<nombre>-<puerto>.app.github.dev`. VS Code muestra un aviso **Open in Browser** al arrancar cada servicio; también los tienes en la pestaña **Ports**.

| Servicio | Comando | Puerto |
|---|---|---|
| Interfaz de MLflow | `python scripts/mlflow_ui.py` | 5000 |
| API de inferencia | `uvicorn aeops.api:app --host 0.0.0.0 --port 8000` | 8000 (`/docs`) |

- `scripts/mlflow_ui.py` detecta que está en Codespaces y autoriza el dominio `*.app.github.dev`. MLflow 3 rechaza por defecto los hosts desconocidos. Si lanzas `mlflow ui` a mano, verás un error de *host* no permitido.
- Los puertos son **privados** por defecto: solo tú puedes abrirlos. Para que otra persona pruebe tu API, en *Ports* haz clic derecho en el puerto 8000 → *Port Visibility → Public*. Vuelve a ponerlo en privado al terminar.

## Docker dentro del Codespace

```bash
python -m aeops.export
docker build -t aeops-api .
docker run --rm -p 8000:8000 -v "$PWD/logs:/app/logs" aeops-api
```

La primera construcción tarda unos minutos, porque descarga la imagen base y TensorFlow.

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| El Codespace arranca en *recovery mode* | Tu copia tiene una configuración antigua del contenedor. En tu fork pulsa **Sync fork**, borra el Codespace y crea uno nuevo. |
| `ModuleNotFoundError: aeops` | `pip install --user -e . --no-deps` |
| El Codespace no arranca con 4 núcleos | Cambia `"cpus": 4` por `2` en `.devcontainer/devcontainer.json` y *Rebuild Container*. Entrenará más despacio. |
| MLflow: "Invalid Host header" | Arráncalo con `python scripts/mlflow_ui.py`, no con `mlflow ui`. |
| `docker: command not found` | Reconstruye el contenedor: *Command Palette → Codespaces: Rebuild Container*. |
