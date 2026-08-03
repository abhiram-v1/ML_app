# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for Mielin.
This bundles Python runtime, dependencies, Qt DLLs, and C++ components.
"""

from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

block_cipher = None

# Get the project root directory
project_root = Path(SPECPATH)

datas = [
    (str(project_root / 'icon.png'), '.'),
    (str(project_root / 'icon.ico'), '.'),
]

datas += collect_data_files('ml_builder', includes=['**/*.json', '**/*.svg'])
datas += collect_data_files('imblearn')
datas += collect_data_files('qtawesome')
datas += collect_data_files('plotly')
# XGBoost 3.3 reads its VERSION file while importing the native C API.
datas += collect_data_files('xgboost', includes=['VERSION', 'py.typed'])
for distribution in ('imbalanced-learn', 'scikit-learn', 'xgboost', 'openml'):
    try:
        datas += copy_metadata(distribution)
    except Exception:
        pass

# XGBoost's Python package loads a native library at runtime. PyInstaller can
# discover the Python modules without automatically preserving this DLL, which
# leaves the installed app unable to import XGBoost. Keep the package-relative
# destination (xgboost/lib) expected by xgboost.libpath.find_lib_path().
binaries = collect_dynamic_libs('xgboost')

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
    'xgboost',
    'openml',
    'torch',
    'scipy',
    'PIL',
    'psutil',
    'pyqtgraph',
    'pynvml',
]
hiddenimports += collect_submodules('ml_builder')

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
    [],
    exclude_binaries=True,
    name='Mielin',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # Set to True for debugging, False for windowed app
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_path,
    version=str(project_root / 'packaging' / 'version_info.txt'),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='Mielin',
)
