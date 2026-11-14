# Instalador del entorno en Windows (x64 y ARM64 / Snapdragon).
# Uso: doble clic en instalar_windows.cmd (en la raiz del proyecto).
#
# - Instala uv si no esta (gestor de Python y dependencias).
# - En Windows ARM64 usa Python x64 (emulado): TensorFlow no tiene version nativa para Windows ARM.
# - Crea el entorno .venv, instala requirements.txt y el paquete aeops, y pasa los tests.
# - Deja un registro completo en instalacion.log.

$ErrorActionPreference = "Continue"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$Log = Join-Path $Root "instalacion.log"
Set-Content -Path $Log -Value "Instalacion iniciada: $(Get-Date -Format s)" -Encoding UTF8
$env:UV_NO_PROGRESS = "1"
$env:TF_CPP_MIN_LOG_LEVEL = "2"
$env:MLFLOW_DISABLE_AGENT_HINT = "1"
$env:PYTHONIOENCODING = "utf-8"

function Log([string]$msg) {
    Write-Host $msg -ForegroundColor Cyan
    Add-Content -Path $Log -Value $msg -Encoding UTF8
}

function Run([string]$desc, [scriptblock]$cmd) {
    Log ""
    Log "==> $desc"
    & $cmd 2>&1 | ForEach-Object {
        $line = $_.ToString()
        Write-Host $line
        Add-Content -Path $Log -Value $line -Encoding UTF8
    }
    if ($LASTEXITCODE -ne 0) {
        Log "ERROR (codigo $LASTEXITCODE) en: $desc"
        Log "INSTALACION FALLIDA"
        exit 1
    }
}

# 1) Arquitectura
$IsArm = ($env:PROCESSOR_ARCHITECTURE -eq "ARM64") -or ($env:PROCESSOR_ARCHITEW6432 -eq "ARM64")
if ($IsArm) {
    $PyRequest = "cpython-3.12-windows-x86_64-none"
    Log "Windows ARM64 detectado: se usara Python 3.12 x64 (emulado) porque TensorFlow no tiene version para Windows ARM."
} else {
    $PyRequest = "3.12"
    Log "Windows x64 detectado: se usara Python 3.12."
}

# 2) Rutas largas: TensorFlow tiene rutas internas muy largas
$LongPaths = (Get-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name LongPathsEnabled -ErrorAction SilentlyContinue).LongPathsEnabled
if ($LongPaths -eq 1) {
    $Venv = Join-Path $Root ".venv"
} else {
    $Venv = Join-Path $env:USERPROFILE ".venvs\mlops"
    Log "Rutas largas desactivadas en Windows: el entorno se crea en una ruta corta ($Venv)."
}
$Py = Join-Path $Venv "Scripts\python.exe"
Log "Entorno: $Venv"

# 3) uv
$UvDir = Join-Path $env:USERPROFILE ".local\bin"
$env:Path = "$UvDir;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Run "Instalando uv" { powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex" }
    $env:Path = "$UvDir;$env:Path"
}
Run "Version de uv" { uv --version }

# 4) Entorno e instalacion
Run "Creando el entorno con Python $PyRequest" { uv venv $Venv --python $PyRequest --seed --allow-existing }
Run "Comprobando el Python del entorno" { & $Py -c "import platform, sys; print(platform.machine(), sys.version)" }
Run "Instalando dependencias (TensorFlow, MLflow, DVC, FastAPI...; varios minutos)" { uv pip install --python $Py -r requirements.txt }
Run "Instalando el paquete aeops" { uv pip install --python $Py -e . --no-deps }

# 5) Verificacion
Run "Probando TensorFlow" { & $Py -c "import tensorflow as tf; print('TensorFlow', tf.__version__); print('suma =', float(tf.reduce_sum(tf.ones((3, 3)))))" }
Run "Probando MLflow y DVC" { & $Py -c "import mlflow, dvc, fastapi; print('MLflow', mlflow.__version__, '| DVC', dvc.__version__, '| FastAPI', fastapi.__version__)" }
Run "Pasando los tests (1-3 minutos)" { & $Py -m pytest -q }

# 6) Instrucciones finales
$Policy = Get-ExecutionPolicy -Scope CurrentUser
Log ""
Log "INSTALACION COMPLETADA"
Log "Para trabajar, abre PowerShell y ejecuta:"
Log "    cd `"$Root`""
Log "    & `"$Venv\Scripts\Activate.ps1`""
if ($Policy -eq "Undefined" -or $Policy -eq "Restricted" -or $Policy -eq "AllSigned") {
    Log "Si Windows no deja ejecutar Activate.ps1, ejecuta una vez:"
    Log "    Set-ExecutionPolicy -Scope CurrentUser RemoteSigned"
}
Log "En VS Code: Ctrl+Shift+P > 'Python: Select Interpreter' > $Py"
