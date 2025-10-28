"""Train quick models for all district/crop combos found in the dataset.

This is a convenience script for demos: it trains short/fast models to populate `models/`.
"""
from src.data_ingest import load_prices
import pandas as pd
import os
from subprocess import run
from src.models.utils import load_obj
from src.features import create_lag_features
from src.ensemble import evaluate_mae
import numpy as np
from sklearn.metrics import mean_squared_error


def main():
    df = load_prices()
    combos = df.groupby(["district", "crop"]).size().reset_index()[["district", "crop"]]
    for _, row in combos.iterrows():
        district = row["district"]
        crop = row["crop"]
        print(f"Training XGB for {district}/{crop}")
        run(["python", "-m", "src.train_xgb", "--district", district, "--crop", crop, "--n_estimators", "100"])
        print(f"Training ARIMA for {district}/{crop}")
        run(["python", "-m", "src.train_arima", "--district", district, "--crop", crop])
        print(f"Training LSTM for {district}/{crop} (10 epochs)")
        run(["python", "-m", "src.train_lstm", "--district", district, "--crop", crop, "--epochs", "10"])

    # after training, compute aggregated performance across all combos
    print("\nEvaluating trained models across all district/crop combos (aggregated)...")
    prices = load_prices()
    holdout_days = 14
    model_kinds = ["xgb", "arima", "lstm"]
    agg = {k: {"y_true": [], "y_pred": []} for k in model_kinds}

    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

    combos = prices.groupby(["district", "crop"]).size().reset_index()[["district", "crop"]]
    for _, row in combos.iterrows():
        district = row["district"]
        crop = row["crop"]
        subset = prices[(prices["district"] == district) & (prices["crop"] == crop)].sort_values("date")
        if len(subset) <= holdout_days + 1:
            continue
        # prepare feature df for lag-based models
        try:
            df_feat = create_lag_features(subset)
            eval_df = df_feat.dropna()
            if len(eval_df) <= holdout_days:
                continue
            train_df = eval_df.iloc[:-holdout_days]
            holdout_df = eval_df.iloc[-holdout_days:]
            truths = holdout_df["price"].values
        except Exception:
            truths = subset.sort_values("date")["price"].values[-holdout_days:]

        # XGB / RF
        xgb_path = os.path.join(models_dir, f"xgb_{district}_{crop}.joblib")
        if os.path.exists(xgb_path):
            try:
                model = load_obj(xgb_path)
                cols = [c for c in holdout_df.columns if c.startswith("price_lag_") or c.startswith("price_roll")]
                X_hold = holdout_df[cols].values
                if len(X_hold) == len(truths):
                    p = model.predict(X_hold)
                    agg["xgb"]["y_true"].extend(truths.tolist())
                    agg["xgb"]["y_pred"].extend(np.ravel(p).tolist())
            except Exception:
                pass

        # ARIMA / naive
        arima_path = os.path.join(models_dir, f"arima_{district}_{crop}.joblib")
        if os.path.exists(arima_path):
            try:
                amodel = load_obj(arima_path)
                p = amodel.predict(steps=holdout_days)
                p = np.ravel(p)
                if len(p) == len(truths):
                    agg["arima"]["y_true"].extend(truths.tolist())
                    agg["arima"]["y_pred"].extend(p.tolist())
            except Exception:
                pass

        # LSTM / MLP fallback
        lstm_path = os.path.join(models_dir, f"lstm_{district}_{crop}.joblib")
        if os.path.exists(lstm_path):
            try:
                wrapper = load_obj(lstm_path)
                if isinstance(wrapper, dict) and "scaler" in wrapper:
                    scaler = wrapper.get("scaler")
                    model = wrapper.get("model")
                    window = wrapper.get("window") or 14
                    seq_all = subset.sort_values("date")["price"].values
                    if len(seq_all) >= window + holdout_days:
                        seq = seq_all[-(holdout_days + window):]
                        s = scaler.transform(seq.reshape(-1, 1)).ravel()
                        X_flat = []
                        for i in range(holdout_days):
                            x_in = np.concatenate([s[i:i+window]])
                            X_flat.append(x_in)
                        X_flat = np.array(X_flat)
                        if hasattr(model, "predict"):
                            p = model.predict(X_flat)
                            p = np.ravel(p)
                            if len(p) == len(truths):
                                agg["lstm"]["y_true"].extend(truths.tolist())
                                agg["lstm"]["y_pred"].extend(p.tolist())
            except Exception:
                pass

    # compute metrics
    rows = []
    metrics = {}
    for k in model_kinds:
        y_true = np.array(agg[k]["y_true"]).ravel() if agg[k]["y_true"] else np.array([])
        y_pred = np.array(agg[k]["y_pred"]).ravel() if agg[k]["y_pred"] else np.array([])
        if y_true.size == 0 or y_pred.size == 0 or y_true.size != y_pred.size:
            print(f"Model {k}: no predictions collected (skipping)")
            continue
        mae = float(evaluate_mae(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        # MAPE safe
        with np.errstate(divide='ignore', invalid='ignore'):
            mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100.0)
        cnt = int(y_true.size)
        rows.append({"model": k, "mae": mae, "rmse": rmse, "mape_pct": mape, "n": cnt})
        metrics[k] = {"mae": mae, "rmse": rmse, "mape_pct": mape, "n": cnt}

    if rows:
        df_rows = pd.DataFrame(rows)
        print("\nAggregated model performance summary (printed only):")
        print(df_rows.to_string(index=False))
    else:
        print("No aggregated metrics computed — no model predictions found across combos.")


if __name__ == "__main__":
    main()
