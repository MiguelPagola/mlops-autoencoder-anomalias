@echo off
rem Instalador del entorno de la clase de MLOps (Windows x64 y ARM64)
cd /d "%~dp0"
echo Instalando el entorno de la clase de MLOps. Tardara unos minutos...
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\instalar_windows.ps1"
echo.
echo Registro completo en instalacion.log
pause
