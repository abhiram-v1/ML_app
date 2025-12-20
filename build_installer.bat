@echo off
REM Build script for creating Windows installer for ML Builder
REM This script builds the executable using PyInstaller and then creates an installer using Inno Setup

setlocal enabledelayedexpansion

echo ========================================
echo ML Builder Installer Build Script
echo ========================================
echo.

REM Get the script directory (project root)
set "PROJECT_ROOT=%~dp0"
cd /d "%PROJECT_ROOT%"

REM Check if Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ and add it to your PATH
    pause
    exit /b 1
)

echo [1/5] Checking/Installing PyInstaller...
python -m pip install --upgrade pip >nul 2>&1
python -m pip install pyinstaller >nul 2>&1
if errorlevel 1 (
    echo ERROR: Failed to install PyInstaller
    pause
    exit /b 1
)
echo PyInstaller installed/updated successfully.
echo.

REM Check if icon.png exists and convert to .ico if needed
if not exist "icon.png" (
    echo WARNING: icon.png not found. The application will use default icon.
    echo.
) else (
    echo Found icon.png - PyInstaller will use it directly.
    echo Note: If icon doesn't appear correctly, convert icon.png to icon.ico
    echo       and update ml_builder.spec to use icon.ico instead.
    echo.
)

REM Clean previous builds
echo [2/5] Cleaning previous builds...
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
if exist "AuroraMLBuilder.exe" del /q "AuroraMLBuilder.exe"
echo Cleanup complete.
echo.

REM Build with PyInstaller
echo [3/5] Building executable with PyInstaller...
echo This may take several minutes...
python -m PyInstaller ml_builder.spec --clean --noconfirm
if errorlevel 1 (
    echo ERROR: PyInstaller build failed
    echo Check the error messages above for details
    pause
    exit /b 1
)
echo PyInstaller build completed successfully.
echo.

REM Check if executable was created
if not exist "dist\AuroraMLBuilder.exe" (
    echo ERROR: Executable not found in dist directory
    echo PyInstaller build may have failed
    pause
    exit /b 1
)
echo Executable created: dist\AuroraMLBuilder.exe
echo.

REM Check for Inno Setup
echo [4/5] Checking for Inno Setup...
set "INNO_SETUP_PATH="
if exist "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" (
    set "INNO_SETUP_PATH=C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
) else if exist "C:\Program Files\Inno Setup 6\ISCC.exe" (
    set "INNO_SETUP_PATH=C:\Program Files\Inno Setup 6\ISCC.exe"
) else if exist "C:\Program Files (x86)\Inno Setup 5\ISCC.exe" (
    set "INNO_SETUP_PATH=C:\Program Files (x86)\Inno Setup 5\ISCC.exe"
) else if exist "C:\Program Files\Inno Setup 5\ISCC.exe" (
    set "INNO_SETUP_PATH=C:\Program Files\Inno Setup 5\ISCC.exe"
)

if "%INNO_SETUP_PATH%"=="" (
    echo WARNING: Inno Setup not found in standard locations.
    echo Please install Inno Setup from https://jrsoftware.org/isdl.php
    echo Or manually compile installer.iss using Inno Setup Compiler
    echo.
    echo The executable is ready at: dist\AuroraMLBuilder.exe
    echo You can distribute this directly or create an installer manually.
    pause
    exit /b 0
)

echo Found Inno Setup at: %INNO_SETUP_PATH%
echo.

REM Compile installer
echo [5/5] Creating installer with Inno Setup...
"%INNO_SETUP_PATH%" installer.iss
if errorlevel 1 (
    echo ERROR: Inno Setup compilation failed
    echo Check installer.iss for errors
    pause
    exit /b 1
)

echo.
echo ========================================
echo Build completed successfully!
echo ========================================
echo.
echo Executable: dist\AuroraMLBuilder.exe
if exist "Output\AuroraMLBuilder_Setup.exe" (
    echo Installer: Output\AuroraMLBuilder_Setup.exe
) else if exist "dist\AuroraMLBuilder_Setup.exe" (
    echo Installer: dist\AuroraMLBuilder_Setup.exe
)
echo.
pause

