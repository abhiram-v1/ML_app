# Building the Windows Installer for Aurora ML Builder

This guide explains how to build a Windows installer (.exe) for the Aurora ML Builder application.

## Prerequisites

Before building the installer, ensure you have the following installed:

1. **Python 3.8 or higher**
   - Download from https://www.python.org/downloads/
   - Make sure Python is added to your PATH

2. **Inno Setup 5 or 6**
   - Download from https://jrsoftware.org/isdl.php
   - Install it (the build script will auto-detect common installation paths)

3. **All Python dependencies**
   - Run: `pip install -r requirements.txt`

4. **Pre-built C++ component** (optional but recommended)
   - The `cpp_viz.pyd` file should already exist in `ml_builder/core/`
   - If not, the app will attempt to build it automatically, but this requires:
     - Visual Studio 2022 with C++ tools
     - CMake 3.20+
     - Qt6 (MSVC variant)

5. **Application icon**
   - Ensure `icon.png` exists in the project root
   - PyInstaller will use it for the executable icon
   - Inno Setup will use it for the installer and shortcuts

## Quick Build

Simply run the build script:

```batch
build_installer.bat
```

The script will:
1. Install/update PyInstaller
2. Clean previous builds
3. Build the executable using PyInstaller
4. Create the installer using Inno Setup

The final installer will be in the `Output` directory as `AuroraMLBuilder_Setup.exe`.

## Manual Build Steps

If you prefer to build manually or the automated script doesn't work:

### Step 1: Install PyInstaller

```batch
pip install pyinstaller
```

### Step 2: Build the Executable

```batch
pyinstaller ml_builder.spec --clean --noconfirm
```

This will create `dist\AuroraMLBuilder.exe`.

### Step 3: Create the Installer

1. Open Inno Setup Compiler
2. Load `installer.iss`
3. Click "Build" → "Compile"

The installer will be created in the `Output` directory.

## Troubleshooting

### PyInstaller Build Fails

- **Missing dependencies**: Ensure all packages in `requirements.txt` are installed
- **Qt DLLs not found**: Check that Qt DLLs exist in `ml_builder/core/`
- **C++ component issues**: The app can run without `cpp_viz.pyd`, but some visualization features may not work

### Inno Setup Not Found

- Install Inno Setup from https://jrsoftware.org/isdl.php
- Or manually compile `installer.iss` using Inno Setup Compiler
- The executable (`dist\AuroraMLBuilder.exe`) can be distributed directly without an installer

### Large Installer Size

The installer will be large (100-300MB) because it bundles:
- Python runtime
- All Python dependencies (PySide6, pandas, numpy, scikit-learn, etc.)
- Qt6 libraries and DLLs
- C++ visualization component

This is normal for a standalone Python application.

### Icon Not Showing

- Ensure `icon.png` exists in the project root
- PyInstaller supports PNG files directly
- If issues persist, convert `icon.png` to `icon.ico` using an online converter or image editor

## Distribution

The final installer (`AuroraMLBuilder_Setup.exe`) is a standalone Windows installer that:
- Installs the application to Program Files
- Creates Start Menu shortcuts
- Optionally creates desktop shortcuts
- Includes uninstaller
- Works on Windows 10/11 (64-bit)

Users can run the installer without having Python or any dependencies pre-installed.

## Beta Version Notes

This is a beta version of the installer. Some features may be simplified:
- Basic installer UI
- Standard installation paths
- No automatic updates (yet)

For production releases, consider:
- Code signing the installer
- Adding license agreement
- Custom installer graphics
- Update checking mechanism

