@echo off
REM Build script for C++ visualization library on Windows

echo Building C++ Visualization Library...

REM Create build directory
if not exist build mkdir build
cd build

REM Configure with CMake - Use Qt MSVC variant
REM Check if QT6_ROOT environment variable is set, otherwise try common paths
set CMAKE_QT_PATH=
if defined QT6_ROOT (
    set CMAKE_QT_PATH=%QT6_ROOT%
)

REM Try to find Qt6 in common installation locations if not set
if "%CMAKE_QT_PATH%"=="" (
    if exist "C:\Qt\6.10.1\msvc2022_64\lib\cmake\Qt6" (
        set CMAKE_QT_PATH=C:\Qt\6.10.1\msvc2022_64
    )
)
if "%CMAKE_QT_PATH%"=="" (
    if exist "C:\Qt\6.9.0\msvc2022_64\lib\cmake\Qt6" (
        set CMAKE_QT_PATH=C:\Qt\6.9.0\msvc2022_64
    )
)
if "%CMAKE_QT_PATH%"=="" (
    if exist "C:\Qt\6.8.0\msvc2022_64\lib\cmake\Qt6" (
        set CMAKE_QT_PATH=C:\Qt\6.8.0\msvc2022_64
    )
)
if "%CMAKE_QT_PATH%"=="" (
    if exist "C:\Qt\6.7.0\msvc2022_64\lib\cmake\Qt6" (
        set CMAKE_QT_PATH=C:\Qt\6.7.0\msvc2022_64
    )
)

if "%CMAKE_QT_PATH%"=="" (
    echo Error: Qt6 not found. Please install Qt6 or set QT6_ROOT environment variable.
    echo Example: set QT6_ROOT=C:\Qt\6.10.1\msvc2022_64
    echo.
    echo You can download Qt6 from: https://www.qt.io/download
    exit /b 1
)

echo Using Qt6 from: %CMAKE_QT_PATH%
cmake .. -DCMAKE_BUILD_TYPE=Release -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="%CMAKE_QT_PATH%"

REM Build
cmake --build . --config Release

REM Copy the output to ml_builder/core
set OUTPUT_DIR=..\..\ml_builder\core
if exist Release\cpp_viz.pyd (
    if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%
    copy /Y Release\cpp_viz.pyd %OUTPUT_DIR%\cpp_viz.pyd
    echo Build complete! Module copied to %OUTPUT_DIR%\cpp_viz.pyd
) else if exist Debug\cpp_viz.pyd (
    if not exist %OUTPUT_DIR% mkdir %OUTPUT_DIR%
    copy /Y Debug\cpp_viz.pyd %OUTPUT_DIR%\cpp_viz.pyd
    echo Build complete! Module copied to %OUTPUT_DIR%\cpp_viz.pyd
) else (
    echo Warning: Could not find cpp_viz.pyd in build output. Please check build errors.
)

cd ..
