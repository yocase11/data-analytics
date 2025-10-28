from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
import numpy as np
import pandas as pd

from src.data_ingest import load_prices, load_production
from src.simulation import simulate_direct_market, what_if_digital_access
from src.models.utils import load_obj
from src.features import create_lag_features

app = FastAPI(title="Agri Forecast API")

# allow all origins for easy local development (you can lock this down later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class PredictRequest(BaseModel):
    district: str
    crop: str
    horizon: int = 7
    models: Optional[List[str]] = None  # e.g. ["xgb","arima","lstm"]


class SimRequest(BaseModel):
    district: str
    crop: str
    days: int = 120
    margin_reduction: float = 0.2
    cost_change: float = 0.0
    adoption: float = 0.5
    premium: float = 0.05


@app.get("/models")
def list_models():
    """Return available model files in the models/ directory."""
    if not os.path.isdir(MODELS_DIR):
        return {"models": []}
    files = [f for f in os.listdir(MODELS_DIR) if f.endswith(".joblib")]
    return {"models": files}


@app.get("/metadata")
def metadata():
    """Return available districts and crops from the processed prices file."""
    path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "processed", "synthetic_prices.csv")
    if not os.path.exists(path):
        return {"districts": [], "crops": []}
    try:
        df = pd.read_csv(path)
        districts = sorted(df["district"].dropna().unique().tolist())
        crops = sorted(df["crop"].dropna().unique().tolist())
        return {"districts": districts, "crops": crops}
    except Exception:
        return {"districts": [], "crops": []}


def _model_path(kind: str, district: str, crop: str):
    # look for specific names (try full and fallback patterns)
    base = os.path.join(MODELS_DIR, f"{kind}_{district}_{crop}.joblib")
    if os.path.exists(base):
        return base
    # try fallback names used by train scripts
    alt = os.path.join(MODELS_DIR, f"{kind}_naive_{district}_{crop}.joblib")
    if os.path.exists(alt):
        return alt
    alt2 = os.path.join(MODELS_DIR, f"{kind}_mlp_{district}_{crop}.joblib")
    if os.path.exists(alt2):
        return alt2
    return None


@app.post("/predict")
def predict(req: PredictRequest):
    prices = load_prices()
    subset = prices[(prices["district"] == req.district) & (prices["crop"] == req.crop)].sort_values("date")
    if subset.empty:
        raise HTTPException(status_code=404, detail="No price data for district/crop")

    available = {}
    preds = {}

    # prepare features for XG/RF
    df_feat = create_lag_features(subset)
    df_feat = df_feat.dropna()
    latest_prices = subset["price"].values

    models_to_try = req.models or ["xgb", "arima", "lstm"]

    for m in models_to_try:
        path = _model_path(m, req.district, req.crop)
        if not path:
            continue
        try:
            obj = load_obj(path)
        except Exception:
            continue
        # XGB / RF style
        if m == "xgb":
            try:
                cols = [c for c in df_feat.columns if c.startswith("price_lag_") or c.startswith("price_roll")]
                X = df_feat[cols].values
                if len(X) == 0:
                    continue
                # predict horizon by rolling last row
                last = X[-1:]
                # naive repeated prediction: use model.predict on same features (approximate)
                pred = []
                model = obj
                for i in range(req.horizon):
                    p = model.predict(last)[0]
                    pred.append(float(p))
                preds["xgb"] = pred
                available["xgb"] = os.path.basename(path)
            except Exception:
                continue
        elif m == "arima":
            try:
                model = obj
                p = model.predict(steps=req.horizon)
                preds["arima"] = [float(x) for x in np.array(p).ravel()]
                available["arima"] = os.path.basename(path)
            except Exception:
                continue
        elif m == "lstm":
            try:
                wrapper = obj
                # wrapper may contain scaler and model
                if isinstance(wrapper, dict) and "scaler" in wrapper:
                    scaler = wrapper.get("scaler")
                    model = wrapper.get("model")
                    window = wrapper.get("window") or 14
                    seq = latest_prices[-window:].reshape(-1, 1)
                    s = scaler.transform(seq).ravel()
                    X = []
                    for i in range(req.horizon):
                        x_in = np.concatenate([s[i:] if i > 0 else s, np.zeros(max(0, i))])[-window:]
                        X.append(x_in)
                    X = np.array(X)
                    # if keras model expects 3D
                    if len(X.shape) == 2 and hasattr(model, "predict"):
                        try:
                            p = model.predict(X.reshape((len(X), window, 1))).ravel()
                        except Exception:
                            p = model.predict(X).ravel()
                    else:
                        p = model.predict(X).ravel()
                    preds["lstm"] = [float(x) for x in p]
                    available["lstm"] = os.path.basename(path)
                else:
                    # try older keras model directly
                    model = obj
                    window = getattr(model, "input_shape", (14,))[0]
                    seq = latest_prices[-window:].reshape(-1, 1)
                    X = []
                    for i in range(req.horizon):
                        x_in = np.concatenate([seq.ravel()[i:] if i > 0 else seq.ravel(), np.zeros(max(0, i))])[-window:]
                        X.append(x_in)
                    X = np.array(X).reshape((len(X), window, 1))
                    p = model.predict(X).ravel()
                    preds["lstm"] = [float(x) for x in p]
                    available["lstm"] = os.path.basename(path)
            except Exception:
                continue

    # ensemble
    ensemble = None
    if preds:
        arrs = [np.array(v) for v in preds.values()]
        minlen = min([len(a) for a in arrs])
        arrs_trim = [a[:minlen] for a in arrs]
        ens = np.mean(arrs_trim, axis=0)
        ensemble = [float(x) for x in ens]

    return {"available": available, "predictions": preds, "ensemble": ensemble}


@app.post("/simulate")
def simulate(req: SimRequest):
    prices = load_prices()
    subset = prices[(prices["district"] == req.district) & (prices["crop"] == req.crop)].sort_values("date").tail(req.days)
    if subset.empty:
        raise HTTPException(status_code=404, detail="No price data for district/crop")

    direct = simulate_direct_market(subset, margin_reduction=req.margin_reduction, cost_percent_change=req.cost_change)
    digital = what_if_digital_access(subset, adoption_rate=req.adoption, premium_if_adopt=req.premium)

    # return compact records
    return {
        "base": subset.to_dict(orient="records"),
        "direct": direct.to_dict(orient="records"),
        "digital": digital.to_dict(orient="records"),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
