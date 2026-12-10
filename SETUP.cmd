@echo off
setlocal
cd /d "%~dp0"
if exist "python\python.exe" goto ready
python -m venv .venv || goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
:ready
call START.cmd
exit /b 0
:fail
echo Install 64-bit Python 3.13 and check your internet connection.
pause
exit /b 1
