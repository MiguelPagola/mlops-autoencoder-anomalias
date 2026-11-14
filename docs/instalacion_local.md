# Opción B · Instalación en tu portátil

Funciona en Windows, macOS (Intel y Apple Silicon) y Linux. **No necesitas Docker**: el bloque 5 se hace con FastAPI en local y el contenedor se ve en Codespaces.

Requisitos: **Git**, **Python 3.11, 3.12 o 3.13** (recomendado 3.12; TensorFlow 2.21 todavía no funciona con 3.14) y unos **4 GB** libres.

## Windows: instalador automático

Haz **doble clic en `instalar_windows.cmd`** (raíz del proyecto). En 5–10 minutos:

1. instala `uv`;
2. crea el entorno con Python 3.12;
3. instala las dependencias;
4. pasa los tests.

Deja un registro en `instalacion.log` y, al terminar, muestra cómo activar el entorno. Si prefieres hacerlo a mano, sigue los pasos de abajo.

### Windows en ARM (Snapdragon, Surface Pro X…)

TensorFlow no publica versión para Windows ARM64. La solución es usar **Python x64**, que Windows ejecuta por emulación; el instalador lo hace automáticamente. A mano:

```powershell
uv venv --python cpython-3.12-windows-x86_64-none
```

Funciona, pero entrena más despacio que en un equipo x64. Para clase, mejor Codespaces.

## Opción recomendada: `uv` (gestiona Python y dependencias)

[`uv`](https://docs.astral.sh/uv/) instala la versión correcta de Python aunque tengas otra en el sistema.

**1. Instalar uv**

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```
```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**2. Clonar el repositorio y crear el entorno**

```bash
git clone <URL-del-repositorio> mlops-autoencoder-anomalias
cd mlops-autoencoder-anomalias
uv venv --python 3.12
```

**3. Activar el entorno** (hazlo en cada terminal nueva)

```bash
source .venv/bin/activate          # macOS / Linux
```
```powershell
.venv\Scripts\Activate.ps1          # Windows (PowerShell)
```

**4. Instalar dependencias**

```bash
uv pip install -r requirements.txt
uv pip install -e . --no-deps
```

## Alternativa: `venv` + `pip` (si ya tienes Python 3.11–3.13)

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

## Comprobar la instalación

```bash
python -c "import tensorflow as tf, mlflow, dvc; print(tf.__version__, mlflow.__version__)"
dvc --version
pytest -q                           # deben pasar todos los tests (~1 min)
```

Después, descarga los datos como indica el [README](../README.md#2-conseguir-los-datos).

## Variables de entorno opcionales (menos mensajes en la terminal)

```bash
export TF_CPP_MIN_LOG_LEVEL=2 MLFLOW_DISABLE_AGENT_HINT=1        # macOS / Linux
```
```powershell
$env:TF_CPP_MIN_LOG_LEVEL="2"; $env:MLFLOW_DISABLE_AGENT_HINT="1"  # Windows
```

## Diferencias con Codespaces

| | Codespaces | Portátil |
|---|---|---|
| Interfaz de MLflow | `python scripts/mlflow_ui.py` → URL `*.app.github.dev` | `python scripts/mlflow_ui.py` → <http://localhost:5000> |
| API | puerto 8000 redirigido | <http://localhost:8000/docs> |
| Docker (bloque 5) | sí | no hace falta: `uvicorn aeops.api:app --port 8000` |
| `curl` en Windows | — | usa `curl.exe` (PowerShell tiene un alias `curl` distinto) o la página `/docs` |

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| `No matching distribution found for tensorflow` | Tu Python es demasiado nuevo (3.14) o antiguo (≤3.10), o es Python para ARM64 en Windows. Crea el entorno con `uv venv --python 3.12` (en ARM: `--python cpython-3.12-windows-x86_64-none`). |
| Windows: no se puede ejecutar `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` y vuelve a intentarlo. |
| Windows: error de rutas largas al instalar | Activa las rutas largas (*Local Group Policy → Enable Win32 long paths*) o clona el repositorio en una carpeta corta, p. ej. `C:\mlops`. |
| `ModuleNotFoundError: aeops` | Falta `pip install -e . --no-deps`, o no has activado el entorno. |
| El puerto 5000 está ocupado (macOS: AirPlay) | `python scripts/mlflow_ui.py --port 5001` |
