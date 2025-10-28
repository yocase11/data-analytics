# run_backend_dev.ps1
# Activates project venv, installs minimal backend deps, and starts the FastAPI uvicorn server.
# Run this from the project root: .\run_backend_dev.ps1

$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$venvPython = Join-Path $root '.venv\Scripts\python.exe'
if (-Not (Test-Path $venvPython)) {
    Write-Error "Venv python not found at $venvPython. Make sure you've created the .venv and activated it."
    exit 1
}

Write-Output "Upgrading pip and installing minimal backend deps (fastapi, uvicorn, pandas, numpy, scikit-learn, joblib, plotly)..."
& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install fastapi uvicorn[standard] pandas numpy scikit-learn joblib plotly

Write-Output "Starting uvicorn in background..."
# Start uvicorn using Start-Process so it doesn't block the current shell
Start-Process -NoNewWindow -FilePath $venvPython -ArgumentList '-m uvicorn src.api_server:app --reload --port 8000'

Write-Output "uvicorn started (check http://127.0.0.1:8000/models). If you need logs, run uvicorn in a foreground shell instead."
