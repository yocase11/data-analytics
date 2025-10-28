"""Train a small LSTM model for a district/crop and save the trained model wrapper."""
import argparse
import os
import sys
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from src.data_ingest import load_prices
from src.models.lstm_model import LSTMModel
from src.models.utils import save_obj


def _check_tensorflow_available():
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


def make_sequences(arr, window=14):
    X, y = [], []
    for i in range(len(arr) - window):
        X.append(arr[i : i + window])
        y.append(arr[i + window])
    X = np.array(X)
    y = np.array(y)
    return X, y


def main(district, crop, out_path=None, window=14, epochs=10):
    df = load_prices()
    subset = df[(df["district"] == district) & (df["crop"] == crop)].copy()
    subset = subset.sort_values("date")
    series = subset["price"].values.astype(float)
    scaler = MinMaxScaler()
    s = scaler.fit_transform(series.reshape(-1, 1)).ravel()
    X, y = make_sequences(s, window)
    if len(X) == 0:
        raise ValueError("Not enough data for the sequence window")

    if _check_tensorflow_available():
        X = X.reshape((X.shape[0], X.shape[1], 1))
        model = LSTMModel(input_shape=(window, 1), epochs=epochs)
        model.fit(X, y)
        out = out_path or f"models/lstm_{district}_{crop}.joblib"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_obj({"scaler": scaler, "model": model}, out)
        print(f"Saved LSTM wrapper to {out}")
    else:
        # fallback: simple MLPRegressor on flattened windows
        print("tensorflow not available — using MLPRegressor fallback for LSTM")
        from sklearn.neural_network import MLPRegressor

        X_flat = X.reshape((X.shape[0], X.shape[1]))
        mlp = MLPRegressor(hidden_layer_sizes=(50,), max_iter=200, random_state=42)
        mlp.fit(X_flat, y)
        out = out_path or f"models/lstm_mlp_{district}_{crop}.joblib"
        os.makedirs(os.path.dirname(out), exist_ok=True)
        save_obj({"scaler": scaler, "model": mlp, "window": window}, out)
        print(f"Saved MLP fallback wrapper to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--district", required=True)
    parser.add_argument("--crop", required=True)
    parser.add_argument("--out", dest="out_path", required=False, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    main(args.district, args.crop, args.out_path, epochs=args.epochs)
