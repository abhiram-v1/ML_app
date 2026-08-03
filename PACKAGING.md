# Mielin Windows Installer

The distributable installer is built in two stages:

1. PyInstaller creates the self-contained desktop bundle in `dist/Mielin`.
2. Inno Setup packages that bundle as `release/Mielin-Setup-1.0.0.exe`.

## Build requirements

- Windows 10 or newer
- 64-bit Python
- Packages from `requirements-build.txt`
- Inno Setup 6

Install the Python build dependencies:

```powershell
python -m pip install -r requirements-build.txt
```

Install Inno Setup 6 from <https://jrsoftware.org/isdl.php>.

## Build

Double-click `build_installer.bat`, or run:

```powershell
.\.venv\Scripts\python.exe export_system.py
```

The installer uses a familiar per-user Windows setup flow and does not require
administrator access. It shows the standard Welcome, installation-folder,
Start Menu folder, additional-tasks, ready, progress, and finish pages. Users can:

- choose the installation location (default: `%LOCALAPPDATA%\Programs\Mielin`);
- choose or disable the Start Menu folder;
- optionally create a desktop shortcut;
- review their choices before installation; and
- optionally launch Mielin when setup completes.

The setup registers Mielin in Windows Installed Apps with a standard uninstaller.
Reinstalling the same or a newer version reuses the previous folder and shortcut
choices.

Mielin launches straight into the app—there is no separate launcher screen. It
stores settings, data, and cache under the standard Windows per-user locations:

- Config: `%APPDATA%\Mielin`
- Data: `%LOCALAPPDATA%\Mielin\Data`
- Cache: `%LOCALAPPDATA%\Mielin\Cache`

These can still be overridden with the `ML_BUILDER_CONFIG_DIR`,
`ML_BUILDER_DATA_DIR`, and `ML_BUILDER_CACHE_DIR` environment variables.
