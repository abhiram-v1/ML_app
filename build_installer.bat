@echo off
setlocal
cd /d "%~dp0"

echo Building the Mielin Windows installer...
set "MIELIN_PYTHON=python"
if exist ".venv\Scripts\python.exe" set "MIELIN_PYTHON=.venv\Scripts\python.exe"

"%MIELIN_PYTHON%" export_system.py %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Mielin installer build failed with exit code %EXIT_CODE%.
)

if /I not "%CI%"=="true" pause
exit /b %EXIT_CODE%
