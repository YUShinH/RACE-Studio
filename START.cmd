@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist "python\python.exe" set "PY=python\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -m tabletop.studio
if errorlevel 1 (
 echo Could not launch. Install Python 3.13 or use the Windows portable edition.
 pause
)
