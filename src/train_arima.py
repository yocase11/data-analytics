"""Train an ARIMA model for a district/crop and save the fitted results."""
import argparse
import os
import sys
import pandas as pd
from src.data_ingest import load_prices
from src.models.arima_model import ARIMAModel
from src.models.utils import save_obj


def _check_statsmodels_available():
    try:
        import statsmodels  # noqa: F401
        return True
    except Exception:
        return False


class NaivePersistence:
    """A tiny persistence model that predicts the last observed value."""
    def __init__(self, last):
        self.last = float(last)

    def predict(self, steps=1):
        import numpy as np

        return np.array([self.last] * steps)


def main(district, crop, out_path=None, order=(1, 1, 1)):
    df = load_prices()
    subset = df[(df["district"] == district) & (df["crop"] == crop)].copy()
    subset = subset.sort_values("date")
    series = subset["price"].values

    if _check_statsmodels_available():
        model = ARIMAModel(order=order)
        model.fit(series)
        out = out_path or f"models/arima_{district}_{crop}.joblib"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_obj(model, out)
        print(f"Saved ARIMA model to {out}")
    else:
        # naive persistence fallback: predict last observed value
        print("statsmodels not available — saving naive persistence fallback model")
        last = series[-1] if len(series) > 0 else 0.0
        fallback = NaivePersistence(last)
        out = out_path or f"models/arima_naive_{district}_{crop}.joblib"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_obj(fallback, out)
        print(f"Saved naive ARIMA fallback model to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--district", required=True)
    parser.add_argument("--crop", required=True)
    parser.add_argument("--out", dest="out_path", required=False, default=None)
    args = parser.parse_args()
    main(args.district, args.crop, args.out_path)
