# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for ML Builder application.
This bundles Python runtime, dependencies, Qt DLLs, and C++ components.
"""

import os
import sys
from pathlib import Path

block_cipher = None

# Get the project root directory
project_root = Path(SPECPATH)

# Function to collect package data files
def collect_package_data(package_name):
    """Collect data files from a package."""
    try:
        import importlib.util
        spec = importlib.util.find_spec(package_name)
        if spec and spec.origin:
            package_path = Path(spec.origin).parent
            data_files = []
            
            # Collect VERSION.txt and other data files
            for data_file in package_path.rglob('*.txt'):
                if data_file.is_file():
                    rel_path = data_file.relative_to(package_path.parent)
                    data_files.append((str(data_file), str(rel_path.parent)))
            
            # Also collect __pycache__ and other common data files
            for pattern in ['*.txt', '*.json', '*.yaml', '*.yml']:
                for data_file in package_path.rglob(pattern):
                    if data_file.is_file():
                        rel_path = data_file.relative_to(package_path.parent)
                        data_files.append((str(data_file), str(rel_path.parent)))
            
            return data_files
    except Exception:
        return []

# Define data files to include
datas = [
    # Qt translations (if needed)
    (str(project_root / 'ml_builder' / 'core' / 'translations'), 'ml_builder/core/translations'),
    # Qt plugins
    (str(project_root / 'ml_builder' / 'core' / 'platforms'), 'ml_builder/core/platforms'),
    (str(project_root / 'ml_builder' / 'core' / 'imageformats'), 'ml_builder/core/imageformats'),
    (str(project_root / 'ml_builder' / 'core' / 'iconengines'), 'ml_builder/core/iconengines'),
    (str(project_root / 'ml_builder' / 'core' / 'styles'), 'ml_builder/core/styles'),
    (str(project_root / 'ml_builder' / 'core' / 'generic'), 'ml_builder/core/generic'),
    (str(project_root / 'ml_builder' / 'core' / 'networkinformation'), 'ml_builder/core/networkinformation'),
    (str(project_root / 'ml_builder' / 'core' / 'tls'), 'ml_builder/core/tls'),
]

# Add imblearn data files (VERSION.txt and others)
try:
    import imblearn
    import site
    # Find imblearn package location
    for site_packages in site.getsitepackages():
        imblearn_path = Path(site_packages) / 'imblearn'
        if imblearn_path.exists():
            # Add VERSION.txt specifically - it needs to be in imblearn/ directory
            version_file = imblearn_path / 'VERSION.txt'
            if version_file.exists():
                datas.append((str(version_file), 'imblearn'))
            break
    # Also try the direct path from the module
    try:
        imblearn_path = Path(imblearn.__file__).parent
        version_file = imblearn_path / 'VERSION.txt'
        if version_file.exists() and (str(version_file), 'imblearn') not in datas:
            datas.append((str(version_file), 'imblearn'))
    except Exception:
        pass
except Exception:
    pass

# Collect all Qt DLLs and C++ components
binaries = []

# Add Qt DLLs from ml_builder/core
qt_dlls = [
    'Qt6Charts.dll',
    'Qt6Core.dll',
    'Qt6Gui.dll',
    'Qt6Network.dll',
    'Qt6OpenGL.dll',
    'Qt6OpenGLWidgets.dll',
    'Qt6Svg.dll',
    'Qt6Widgets.dll',
    'D3Dcompiler_47.dll',
    'icuuc.dll',
    'opengl32sw.dll',
]

for dll in qt_dlls:
    dll_path = project_root / 'ml_builder' / 'core' / dll
    if dll_path.exists():
        binaries.append((str(dll_path), '.'))

# Add C++ visualization module
cpp_viz_path = project_root / 'ml_builder' / 'core' / 'cpp_viz.pyd'
if cpp_viz_path.exists():
    binaries.append((str(cpp_viz_path), '.'))

# Hidden imports for PySide6 and other packages
hiddenimports = [
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'PySide6.QtCharts',
    'PySide6.QtOpenGL',
    'PySide6.QtOpenGLWidgets',
    'PySide6.QtSvg',
    'PySide6.QtNetwork',
    'pandas',
    'numpy',
    'sklearn',
    'sklearn.ensemble',
    'sklearn.linear_model',
    'sklearn.neighbors',
    'sklearn.naive_bayes',
    'sklearn.metrics',
    'sklearn.preprocessing',
    'sklearn.model_selection',
    'imblearn',
    'imblearn.over_sampling',
    'plotly',
    'qtawesome',
    'joblib',
    'ml_builder',
    'ml_builder.core',
    'ml_builder.core.cpp_viz_bindings',
    'ml_builder.ui',
]

a = Analysis(
    ['main.py'],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[str(project_root / 'hooks')],  # Add hooks directory
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

# Collect additional data files using PyInstaller's collectors
from PyInstaller.utils.hooks import collect_data_files, collect_submodules

# Collect imblearn data files - this is critical for VERSION.txt
try:
    imblearn_datas = collect_data_files('imblearn')
    if imblearn_datas:
        a.datas += imblearn_datas
    else:
        # Fallback: manually add VERSION.txt if collect_data_files doesn't work
        try:
            import imblearn
            import site
            for site_packages in site.getsitepackages():
                imblearn_dir = Path(site_packages) / 'imblearn'
                version_file = imblearn_dir / 'VERSION.txt'
                if version_file.exists():
                    a.datas.append((str(version_file), 'imblearn'))
                    break
        except Exception:
            pass
except Exception as e:
    # Fallback: manually add VERSION.txt
    try:
        import imblearn
        import site
        for site_packages in site.getsitepackages():
            imblearn_dir = Path(site_packages) / 'imblearn'
            version_file = imblearn_dir / 'VERSION.txt'
            if version_file.exists():
                a.datas.append((str(version_file), 'imblearn'))
                break
    except Exception:
        pass

# Icon file - PyInstaller supports PNG directly, but .ico is preferred for Windows
# If you have icon.ico, use that instead for better Windows integration
icon_path = project_root / 'icon.ico'
if not icon_path.exists():
    # Fallback to PNG if ICO doesn't exist
    icon_path = project_root / 'icon.png'
    if not icon_path.exists():
        icon_path = None
    else:
        icon_path = str(icon_path)
else:
    icon_path = str(icon_path)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='AuroraMLBuilder',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,  # Set to True for debugging, False for windowed app
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path,
)

