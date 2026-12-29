@echo off
rem [cheesecake] Installs everything into .venv next to this file. Safe to run again
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 is missing. Install it from python.org, then run this again.
    goto failed
  )
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
".venv\Scripts\python.exe" -m pip install --no-deps -e . || goto failed
echo.
echo Done. Start with JamesArm.bat, or "JamesArm.bat sim" to try it without the robot.
if "%~1"=="" pause
exit /b 0
:failed
echo.
echo Setup did not finish. Read the error above.
if "%~1"=="" pause
exit /b 1
