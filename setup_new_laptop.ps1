param(
    [switch]$InstallDeps,
    [switch]$InstallBuildDeps,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $ProjectRoot ".venv"
$PythonExe = Join-Path $VenvPath "Scripts\python.exe"
$ActivateScript = Join-Path $VenvPath "Scripts\Activate.ps1"

Write-Host "Mielin new laptop setup" -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"

if (-not (Test-Path $VenvPath)) {
    Write-Host "Creating virtual environment at .venv..."
    & $Python -m venv $VenvPath
}
else {
    Write-Host "Virtual environment already exists at .venv"
}

if (-not (Test-Path $PythonExe)) {
    throw "Could not find venv Python at $PythonExe"
}

if ($InstallDeps -or $InstallBuildDeps) {
    Write-Host "Upgrading pip..."
    & $PythonExe -m pip install --upgrade pip
}

if ($InstallDeps) {
    Write-Host "Installing application dependencies from requirements.txt..."
    & $PythonExe -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
}

if ($InstallBuildDeps) {
    Write-Host "Installing build dependencies from requirements-build.txt..."
    & $PythonExe -m pip install -r (Join-Path $ProjectRoot "requirements-build.txt")
}

Write-Host ""
Write-Host "Setup ready." -ForegroundColor Green
Write-Host "Activate it with:"
Write-Host "  .\.venv\Scripts\Activate.ps1" -ForegroundColor Yellow
Write-Host "Run Mielin with:"
Write-Host "  python main.py" -ForegroundColor Yellow
