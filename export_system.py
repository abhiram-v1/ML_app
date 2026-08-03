from __future__ import annotations

import argparse
import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
APP_NAME = "Mielin"
APP_VERSION = "1.0.0"
DIST_DIR = PROJECT_ROOT / "dist" / APP_NAME
APP_EXE = DIST_DIR / f"{APP_NAME}.exe"
INSTALLER_EXE = PROJECT_ROOT / "release" / f"{APP_NAME}-Setup-{APP_VERSION}.exe"


def heading(text: str) -> None:
    print(f"\n{'=' * 64}\n{text}\n{'=' * 64}")


def validate_sources() -> None:
    heading("1. Validating Mielin packaging sources")
    required_files = (
        "main.py",
        "ml_builder.spec",
        "installer.iss",
        "icon.png",
        "icon.ico",
        "packaging/version_info.txt",
    )
    missing = [name for name in required_files if not (PROJECT_ROOT / name).is_file()]
    if missing:
        raise SystemExit(f"Missing required packaging files: {', '.join(missing)}")

    modules = ("PyInstaller", "PySide6", "pandas", "sklearn", "torch", "xgboost")
    missing_modules = [name for name in modules if importlib.util.find_spec(name) is None]
    if missing_modules:
        raise SystemExit(
            "Missing build dependencies: "
            + ", ".join(missing_modules)
            + "\nInstall the application requirements and requirements-build.txt first."
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "py_compile",
            "main.py",
            "ml_builder/core/config_manager.py",
            "ml_builder/core/dataset_manager.py",
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )
    print("Source, icon, metadata, and Python syntax checks passed.")


def build_application(clean: bool) -> None:
    heading("2. Building the Mielin desktop application")
    if clean:
        for directory in ("build", "dist"):
            path = PROJECT_ROOT / directory
            if path.exists():
                shutil.rmtree(path)

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "ml_builder.spec",
        "--noconfirm",
    ]
    if clean:
        command.append("--clean")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    if not APP_EXE.is_file():
        raise SystemExit(f"PyInstaller did not create the expected executable: {APP_EXE}")
    validate_application_bundle()
    print(f"Application bundle created: {DIST_DIR}")


def validate_application_bundle() -> None:
    """Fail before installer creation when required packaged files are unusable."""
    if not APP_EXE.is_file():
        raise SystemExit(f"Application bundle not found: {APP_EXE}")
    if not (DIST_DIR / "_internal" / "icon.png").is_file():
        raise SystemExit("The packaged application is missing icon.png.")
    if not (DIST_DIR / "_internal" / "icon.ico").is_file():
        raise SystemExit("The packaged application is missing icon.ico.")
    xgboost_dll = DIST_DIR / "_internal" / "xgboost" / "lib" / "xgboost.dll"
    if not xgboost_dll.is_file():
        raise SystemExit(
            "The packaged application is missing xgboost/lib/xgboost.dll. "
            "The installer would ship a broken XGBoost node."
        )

    # Loading this exact packaged DLL catches missing transitive native
    # dependencies without launching an unsigned executable. Some Windows
    # Application Control policies block locally-built EXEs before they run.
    if sys.platform == "win32":
        ctypes.WinDLL(str(xgboost_dll))
    print("Packaged XGBoost DLL presence and native-load probe passed.")

    # CI and developer machines that permit unsigned local executables can opt
    # into the full frozen import/fit/predict test.
    if os.environ.get("MIELIN_RUN_FROZEN_SELF_TEST") == "1":
        subprocess.run(
            [str(APP_EXE), "--packaging-self-test=xgboost"],
            cwd=PROJECT_ROOT,
            check=True,
            timeout=120,
        )
        print("Frozen XGBoost import, fit, and prediction probe passed.")


def find_inno_compiler() -> Path:
    configured = os.environ.get("INNO_SETUP_COMPILER")
    if configured:
        compiler = Path(configured)
        if compiler.is_file():
            return compiler

    candidates = (
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        Path.home() / "AppData/Local/Programs/Inno Setup 6/ISCC.exe",
        PROJECT_ROOT / "tools/Inno Setup 6/ISCC.exe",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "Inno Setup 6 was not found. Install it from https://jrsoftware.org/isdl.php "
        "and run this build again."
    )


def build_installer() -> None:
    heading("3. Building the downloadable Windows installer")
    validate_application_bundle()

    compiler = find_inno_compiler()
    (PROJECT_ROOT / "release").mkdir(exist_ok=True)
    subprocess.run([str(compiler), "installer.iss"], cwd=PROJECT_ROOT, check=True)
    if not INSTALLER_EXE.is_file():
        raise SystemExit(f"Inno Setup did not create the expected installer: {INSTALLER_EXE}")
    print(f"Installer created: {INSTALLER_EXE}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Mielin Windows installer.")
    parser.add_argument("--installer-only", action="store_true", help="Reuse dist/Mielin and only compile the installer.")
    parser.add_argument("--app-only", action="store_true", help="Build dist/Mielin without compiling the installer.")
    parser.add_argument("--no-clean", action="store_true", help="Keep existing PyInstaller build files.")
    args = parser.parse_args()
    if args.installer_only and args.app_only:
        parser.error("--installer-only and --app-only cannot be used together")
    return args


def main() -> int:
    args = parse_args()
    validate_sources()
    if not args.installer_only:
        build_application(clean=not args.no_clean)
    if not args.app_only:
        build_installer()

    heading("Build complete")
    if args.app_only:
        print(f"Application bundle: {DIST_DIR}")
    else:
        print(f"Share this file: {INSTALLER_EXE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
