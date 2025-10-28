# AI-Driven Agricultural Market Forecasting & Middlemen Impact Analysis

A compact end-to-end demo for synthetic agricultural market forecasting, model training and a Streamlit dashboard to explore data and simulate the impact of cutting out middlemen.

## Run from GitHub (quick steps)

Follow these steps after cloning the repository to get the backend, frontend and dashboard running on a Windows machine (PowerShell). These are copy-paste ready commands.

1) Clone the repository

```powershell
git clone https://github.com/yocase11/data-analytics.git
cd data-analytics
```

2) Install Git LFS (required to fetch pretrained model binaries)

If you see pointer files inside `models/` instead of real `.joblib` files, install Git LFS and pull the objects:

```powershell
# Download and install Git LFS for Windows: https://git-lfs.github.com/ (one-time per machine)
git lfs install
git lfs pull
```

3) Create & activate a Python virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4) Install Python dependencies

```powershell
# Full environment (recommended for faculty/demo)
pip install -r requirements.txt
```

5) Run the backend (FastAPI)

Option A — helper script (recommended):

```powershell
./run_backend_dev.ps1
```

Option B — run uvicorn directly:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn src.api_server:app --reload --port 8000
```

Open the API at http://127.0.0.1:8000 and the interactive docs at http://127.0.0.1:8000/docs

6) Run the frontend (React)

```powershell
cd frontend
npm install
npm start
```

Open the frontend at http://localhost:3000 (it calls the backend by default).

7) Run the Streamlit dashboard (optional)

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/dashboard_streamlit.py
```

8) Run tests

```powershell
.\.venv\Scripts\Activate.ps1
pytest -q
```

## Models & data

- Processed data lives under `data/processed`. To regenerate synthetic data:

```powershell
.\.venv\Scripts\Activate.ps1
python -m src.synthetic_data --out_dir data/processed --days 365
```

- Pretrained model artifacts are stored in `models/` and tracked using Git LFS in this repository. If you cloned the repo and see small pointer files (text starting with `version https://git-lfs.github.com/spec`), run:

```powershell
# after installing Git LFS
git lfs pull
```

Alternative (if you don't want to use Git LFS): I can add a `scripts/download_models.ps1` that downloads models from a cloud location (S3/Drive) into `models/` and verifies checksums. Tell me if you want that.

## Troubleshooting & notes

- If the frontend can't reach the backend, check CORS settings and verify the backend is running on port 8000.
- If `pip install -r requirements.txt` fails on TensorFlow or XGBoost, try installing those packages separately or use a machine with the appropriate platform support.
- If tests fail, run `pytest -q` to see failing traces and paste them here for help.

## Reproducibility

- `requirements.txt` lists required packages; for exact reproducibility consider creating a `pip freeze > requirements-freeze.txt` or using a `conda` environment file.

## Files of interest

- `src/` — backend, training scripts, model wrappers and the Streamlit dashboard.
- `frontend/` — React app (start with `npm install` then `npm start`).
- `data/processed/` — generated datasets used by the dashboard.
- `models/` — pretrained model artifacts (`*.joblib`) tracked via Git LFS.

If you'd like, I can also:
- Add a short note at the top of this README reminding users to install Git LFS before cloning (I can add this now).
- Add `scripts/download_models.ps1` to allow non-LFS downloads from a cloud bucket.
- Add a CI job to run tests on push.

---

Full project documentation and extended usage examples are lower in this file (examples for training, ingestion from Kaggle, R visualizations, and developer notes). If you want a separate `RUNNING.md` or a condensed one-page quickstart for faculty, I can add that too.

# For faculty — quick guide
This section gives a short, focused checklist and copy-paste commands so faculty can run and review the project end-to-end.
Quick checklist
- Clone the repository and inspect files (models are ignored by default): ensure `requirements.txt` and `frontend/package.json` are present.
- Create a Python virtual environment, install dependencies, and run the backend API or dashboard.
- Install Node (LTS) and run the frontend with `npm install` / `npm start` inside `frontend/`.

Prerequisites (Windows PowerShell)

1) Create and activate virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install Python dependencies

```powershell
# Full environment (recommended for faculty demo)
pip install -r requirements.txt
```

Run the backend API (FastAPI/uvicorn)

Option A — using the included helper script (recommended):

```powershell
./run_backend_dev.ps1
```

Option B — start uvicorn directly:

```powershell
& .\.venv\Scripts\Activate.ps1
uvicorn src.api_server:app --reload --port 8000
```

The API will be available at http://127.0.0.1:8000/ and the OpenAPI docs at http://127.0.0.1:8000/docs

Run the frontend (React)

```powershell
cd frontend
npm install
npm start
```

Then open the frontend at http://localhost:3000 (the frontend calls the backend API by default).

Run the Streamlit dashboard

```powershell
& .\.venv\Scripts\Activate.ps1
streamlit run src/dashboard_streamlit.py
```

Run tests

```powershell
& .\.venv\Scripts\Activate.ps1
pytest -q
```

Data & models
- The project stores generated data in `data/processed`. Run `python -m src.synthetic_data` to regenerate.
- The `models/` directory is listed in `.gitignore` and is not pushed by default to avoid large binaries. If your faculty need the pretrained models (joblib files), choose one of these options:
	- Option 1 (recommended for reproducible local runs): provide model files via a shared cloud link (Google Drive/Dropbox/S3) and add a short download script. Add instructions here and download the files into `models/` before running the dashboard or API.
	- Option 2 (if you prefer Git): enable Git LFS and track model files. Example:

```powershell
git lfs install
git lfs track "models/*.joblib"
git add .gitattributes
git add models/*.joblib
git commit -m "Add model artifacts via Git LFS"
git push origin main
```

Reproducibility notes
- `requirements.txt` pins major packages but not hashes — for exact reproducibility consider generating a `pip`-freeze or a `conda` environment.yml.
- Some models (LSTM/TensorFlow) may print warnings on first run; these are harmless for demos but should be addressed for production.

If you want me to: I can set up Git LFS for the repo and move selected model files into LFS, or I can add a small PowerShell script that downloads model artifacts from a cloud location into `models/` automatically.

Support / contact
If the faculty run into any issues, tell me which step failed (error text or logs) and I will fix the instructions or update the code/scripts accordingly.

-- End of faculty guide --
# AI-Driven Agricultural Market Forecasting & Middlemen Impact Analysis

Overview
--------
This repository contains a compact, end-to-end demonstration of synthetic agricultural market forecasting and a small simulation framework to measure the potential impact of cutting out middlemen. It includes:

- Synthetic data generation for crop prices and production (`src/synthetic_data.py`).
- Forecasting model wrappers and training scripts for XGBoost, ARIMA, and LSTM (`src/models/*`, `src/train_*.py`).
- Simple ensemble and evaluation utilities (`src/ensemble.py`).
- Economic what-if simulations to estimate farmer revenue under different scenarios (`src/simulation.py`).
- A Streamlit dashboard to explore data, run simulations and queue model training (`src/dashboard_streamlit.py`).
- A small background job manager that runs training jobs asynchronously (`src/train_manager.py`).
- Tests that validate data generation, ingestion, and quick training smoke checks (`tests/`).

This project is designed for research/prototyping and educational use. The synthetic data is intentionally simple and designed to be readable and extendable.

Quick start (Windows PowerShell)
--------------------------------
1) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies (minimal or full)

```powershell
# Minimal (fast, useful for running tests and dashboard with basic features)
pip install pandas numpy scikit-learn pytest

# Full (includes TensorFlow, XGBoost, Streamlit, statsmodels)
pip install -r requirements.txt
```

3) Generate synthetic data

```powershell
python -m src.synthetic_data --out_dir data/processed --days 365
```

4) Run tests

```powershell
pytest -q
```

5) Run the dashboard

```powershell
streamlit run src/dashboard_streamlit.py
```

Files and important modules
---------------------------
- `src/synthetic_data.py` — generator for `data/processed/synthetic_prices.csv` and `synthetic_production.csv`.
- `src/data_ingest.py` — helpers to load processed data.
- `src/preprocess.py`, `src/features.py` — cleaning and simple lag/rolling features.
- `src/models/` — lightweight wrappers:
	- `xgb_model.py` — XGBoost wrapper (lazy import).
	- `arima_model.py` — ARIMA wrapper using statsmodels.
	- `lstm_model.py` — Keras LSTM wrapper.
	- `utils.py` — model save/load helpers.
- `src/train_xgb.py`, `src/train_arima.py`, `src/train_lstm.py` — CLI training scripts.
- `src/train_all.py` — convenience script to train models for all district/crop combos.
- `src/train_manager.py` — lightweight background job manager for async training.
- `src/ensemble.py` — simple averaging ensemble and MAE evaluation.
- `src/simulation.py` — middlemen impact and digital access what-if analyses.
- `src/dashboard_streamlit.py` — Streamlit UI: visualize data, simulate scenarios, queue training and view job status.
- `setup_and_test.ps1` — PowerShell helper to create venv, install minimal/full deps, generate data, and run tests.

Using external datasets (Kaggle)
--------------------------------
You can augment the synthetic data with external datasets such as the "Crop yield in Indian states" dataset from Kaggle.

1) Download the dataset (using the Kaggle CLI or from the website):

```powershell
# install kaggle CLI if you don't have it
pip install kaggle

# place your kaggle.json credentials under %USERPROFILE%\.kaggle\kaggle.json
# then download (example dataset slug):
kaggle datasets download -d akshatgupta7/crop-yield-in-indian-states-dataset -p /path/to/download --unzip
```

2) Run the ingestion script to convert the dataset to the project's production CSV format:

```powershell
& .\.venv\Scripts\Activate.ps1
python -m src.ingest_kaggle --input /path/to/download --out_dir data/processed --out_file kaggle_production.csv --year 2019
```

This will write `data/processed/kaggle_production.csv` with columns matching the project's `synthetic_production.csv` format: `district,crop,area_ha,yield_per_ha,annual_production`.

If you want, I can also add a small notebook that compares the Kaggle data to the synthetic data and merges them for downstream modeling.

Synthetic data storage
----------------------

Generated synthetic datasets are saved under `data/processed`. See `OUTCOMES.md` for a summary of the dataset and project outcomes. Key files:

- `data/processed/synthetic_prices.csv`
- `data/processed/synthetic_production.csv`

To regenerate synthetic data, run:

```powershell
& .\.venv\Scripts\Activate.ps1
python -m src.synthetic_data --out_dir data/processed --days 365
```

How the dashboard works
----------------------
- The dashboard reads `data/processed/synthetic_prices.csv` and `synthetic_production.csv`.
- It allows you to select crop/district and view price time series.
- You can run simulations (direct market, adoption what-if) to estimate revenue differences.
- You can queue training jobs (XGBoost, ARIMA, LSTM) for the selected district/crop — jobs run in background and status is saved to `models/train_jobs.json`.

Notes, limitations and next steps
--------------------------------
- This is a prototype: training jobs are executed via subprocess calls and tracked in a JSON file. For production use, move to a proper job queue and persist logs/outputs.
- The synthetic data generator is simplistic; adding weather/soil features and more realistic market events will improve model realism.
- Model hyperparameters are small and tuned for speed; for serious experiments tune and evaluate properly.
- Warnings from TensorFlow/Keras about input shapes may appear during training — harmless for quick demos but can be addressed by refactoring model build code.

License
-------
MIT

Contact / Next steps
--------------------
If you'd like, I can:
- Add an example notebook demonstrating EDA, model training, and simulation analysis.
- Improve model persistence and logging (per-job logs and saved artifacts).
- Add a CI workflow to run tests on push.

To continue, tell me which of the above you'd like next and I'll implement it.

R visualizations
----------------
There is a small R script that produces ggplot2 visualizations from the project's data. It will prefer the processed Kaggle output (`data/processed/kaggle_production.csv`) if present, otherwise it will read `crop_yield.csv` from the repo root.

Run the script with Rscript (example):

```powershell
# install required R packages first (run in an R session):
# install.packages(c('readr','dplyr','ggplot2','stringr','tidyr','viridis','optparse'))

Rscript scripts/visualize_crop_yield.R --outdir plots --year 2005 --crop Rice
```

The script will write PNG files and a summary CSV into the `plots/` directory.
#   f d a _ n e w 
 
 