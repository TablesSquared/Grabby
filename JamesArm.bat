@echo off
rem [cheesecake] No word: real robot. sim: all simulated. camera: real camera only. fix: arm answers with code -1
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
if "%~1"=="" "%PY%" -m jamesarm --open --config real.yaml experimental & goto end
if /i "%~1"=="camera" "%PY%" -m jamesarm --open --config camera.yaml run & goto end
if /i "%~1"=="sim" "%PY%" -m jamesarm --open experimental & goto end
if /i "%~1"=="fix" "%PY%" fix_arm.py & goto end
echo Unknown word: %~1. Use nothing, sim, camera or fix.
:end
pause
