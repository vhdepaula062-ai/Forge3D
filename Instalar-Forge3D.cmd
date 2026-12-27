@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" py -3.12 -m venv .venv312
if errorlevel 1 exit /b 1
if not exist ".venv312\Scripts\python.exe" exit /b 1
set PIP_CACHE_DIR=%CD%\tmp\pipcache
".venv312\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
echo Instalacao base concluida. Execute Abrir-Forge3D.cmd.
