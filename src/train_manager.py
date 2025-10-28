"""Simple background training job manager.

Allows starting training jobs (xgb, arima, lstm) in background threads and tracks status in a JSON file.
This keeps Streamlit UI responsive while training runs.
"""
import threading
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

JOB_FILE = Path("models") / "train_jobs.json"
_jobs_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}


def _persist_jobs():
    try:
        JOB_FILE.parent.mkdir(parents=True, exist_ok=True)
        with JOB_FILE.open("w", encoding="utf-8") as f:
            json.dump(_jobs, f, default=str, indent=2)
    except Exception:
        pass


def _load_jobs():
    global _jobs
    if JOB_FILE.exists():
        try:
            with JOB_FILE.open("r", encoding="utf-8") as f:
                _jobs = json.load(f)
        except Exception:
            _jobs = {}


def _make_job_id(model_type, district, crop):
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return f"{model_type}_{district}_{crop}_{ts}"


def get_jobs():
    with _jobs_lock:
        _load_jobs()
        return dict(_jobs)


def start_training(model_type: str, district: str, crop: str):
    """Start a training job in background. Returns job_id."""
    job_id = _make_job_id(model_type, district, crop)
    job = {
        "id": job_id,
        "model": model_type,
        "district": district,
        "crop": crop,
        "status": "queued",
        "start_time": None,
        "end_time": None,
        "message": "",
    }
    with _jobs_lock:
        _load_jobs()
        _jobs[job_id] = job
        _persist_jobs()

    thread = threading.Thread(target=_run_job, args=(job_id, model_type, district, crop), daemon=True)
    thread.start()
    return job_id


def _run_job(job_id, model_type, district, crop):
    from subprocess import run

    with _jobs_lock:
        job = _jobs.get(job_id, {})
        job["status"] = "running"
        job["start_time"] = datetime.utcnow().isoformat()
        _jobs[job_id] = job
        _persist_jobs()

    try:
        # call the training module via subprocess to avoid heavy imports in this thread
        if model_type == "xgb":
            cmd = ["python", "-m", "src.train_xgb", "--district", district, "--crop", crop]
        elif model_type == "arima":
            cmd = ["python", "-m", "src.train_arima", "--district", district, "--crop", crop]
        elif model_type == "lstm":
            cmd = ["python", "-m", "src.train_lstm", "--district", district, "--crop", crop, "--epochs", "1"]
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        # run synchronously but in background thread
        result = run(cmd)
        if result.returncode == 0:
            status = "done"
            message = "Completed successfully"
        else:
            status = "error"
            message = f"Exit code {result.returncode}"
    except Exception as e:
        status = "error"
        message = str(e)

    with _jobs_lock:
        job = _jobs.get(job_id, {})
        job["status"] = status
        job["end_time"] = datetime.utcnow().isoformat()
        job["message"] = message
        _jobs[job_id] = job
        _persist_jobs()


# load jobs on import
_load_jobs()
