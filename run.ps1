# Primary Windows entrypoint for Problem 5 - Autonomous Portfolio Management System
Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating Python 3.12 virtual environment via uv..."
    uv venv --python 3.12 --seed .venv
    & $VenvPython -m pip install -r requirements.txt
    & $VenvPython -m pip install --no-deps -e .
}

& (Join-Path $RepoRoot ".venv\Scripts\Activate.ps1")
python -m pms run --profile sample @args
