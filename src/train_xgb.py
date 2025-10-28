"""Train a lightweight XGBoost model on lag features for a given district and crop.

Usage: python -m src.train_xgb --district DistrictA --crop Tomato --out models/xgb_{district}_{crop}.joblib
"""
import argparse
import os
import sys
import pandas as pd
from src.data_ingest import load_prices
from src.features import create_lag_features
from src.models.xgb_model import XGBModel
from src.models.utils import save_obj


def _check_xgboost_available():
    try:
        import xgboost  # noqa: F401
        return True
    except Exception:
        return False


def prepare(df):
    df = create_lag_features(df)
    df = df.dropna()
    X = df[[c for c in df.columns if c.startswith("price_lag_") or c.startswith("price_roll")]]
    y = df["price"]
    return X, y


def main(district, crop, out_path, n_estimators=100):
    df = load_prices()
    subset = df[(df["district"] == district) & (df["crop"] == crop)].copy()
    subset = subset.sort_values("date")
    X, y = prepare(subset)

    if _check_xgboost_available():
        model = XGBModel(n_estimators=n_estimators, max_depth=4)
        model.fit(X.values, y.values)
        save_obj(model, out_path)
        print(f"Saved XGBoost model to {out_path}")
    else:
        # fallback to scikit-learn RandomForestRegressor (lightweight)
        print("xgboost not available — using RandomForest fallback")
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=6, random_state=42)
        rf.fit(X.values, y.values)
        save_obj(rf, out_path)
        print(f"Saved RandomForest fallback model to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--district", required=True)
    parser.add_argument("--crop", required=True)
    parser.add_argument("--out", dest="out_path", required=False, default=None)
    parser.add_argument("--n_estimators", type=int, default=100)
    args = parser.parse_args()
    out = args.out_path or f"models/xgb_{args.district}_{args.crop}.joblib"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    main(args.district, args.crop, out, n_estimators=args.n_estimators)
