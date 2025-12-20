"""
PyInstaller hook for imblearn package.
This ensures VERSION.txt and other data files are included.
"""
from PyInstaller.utils.hooks import collect_data_files, collect_all

# Collect all data files from imblearn
datas, binaries, hiddenimports = collect_all('imblearn')

# Explicitly ensure VERSION.txt is included
try:
    import imblearn
    import os
    imblearn_path = os.path.dirname(imblearn.__file__)
    version_file = os.path.join(imblearn_path, 'VERSION.txt')
    if os.path.exists(version_file):
        datas.append((version_file, 'imblearn'))
except Exception:
    pass

