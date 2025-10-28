# Setup virtual environment, install minimal deps, generate data, and run tests
param(
    [switch]$Full = $false
)

Write-Output "Creating venv .venv..."
python -m venv .venv
Write-Output "Activating venv..."
.\.venv\Scripts\Activate.ps1
Write-Output "Upgrading pip..."
python -m pip install --upgrade pip

if ($Full) {
    Write-Output "Installing full requirements.txt"
    pip install -r requirements.txt
} else {
    Write-Output "Installing minimal requirements (pandas, numpy, scikit-learn, pytest)"
    pip install pandas numpy scikit-learn pytest
}

Write-Output "Generating synthetic data..."
python -m src.synthetic_data --out_dir data/processed --days 365

Write-Output "Running pytest..."
pytest -q

Write-Output "Done. If you need the full ML stack, re-run this script with -Full switch."
