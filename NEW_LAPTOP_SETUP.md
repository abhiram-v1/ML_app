# Mielin New Laptop Setup

This zip contains the project source, docs, icons, packaging scripts, and Python
requirements. It intentionally does not include generated builds, caches, saved
models, or installed Python packages.

## 1. Copy And Extract

Extract the zip anywhere you like, for example:

```powershell
C:\Users\<you>\Projects\ml_node_app
```

## 2. Install System Requirements

Install these on the new laptop:

- Python 3.11 or newer, 64-bit
- Git, optional but recommended
- Inno Setup 6, only if you want to build the Windows installer

## 3. Create The Environment

Open PowerShell in the extracted folder and run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup_new_laptop.ps1
```

That creates `.venv` and shows the activation command.

When you are ready to install Python packages:

```powershell
.\setup_new_laptop.ps1 -InstallDeps
```

For packaging tools too:

```powershell
.\setup_new_laptop.ps1 -InstallDeps -InstallBuildDeps
```

## 4. Run The App

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

## 5. Build Later

When dependencies and Inno Setup are installed:

```powershell
python export_system.py
```

The installer output is written to `release\Mielin-Setup-1.0.0.exe`.
