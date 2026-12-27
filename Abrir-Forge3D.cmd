@echo off
cd /d "%~dp0"
if not exist ".venv312\Scripts\python.exe" (echo Execute Instalar-Forge3D.cmd primeiro. & exit /b 1)
set HOST=127.0.0.1
set PORT=8787
".venv312\Scripts\python.exe" -B server.py
