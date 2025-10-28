"""Streamlit dashboard to explore synthetic data and simulations."""
try:
    import streamlit as st
except Exception:
    st = None
import pandas as pd
import sys
import os

# Ensure the repository root (project folder) is on sys.path so `from src import ...` works
# when Streamlit runs the script from a different working directory.
# Add a few candidate roots to sys.path to handle different invocation contexts
candidates = []
try:
    # parent of src (project root)
    candidates.append(os.path.dirname(os.path.dirname(__file__)))
    # parent of current file
    candidates.append(os.path.dirname(__file__))
except Exception:
    pass
# current working directory
candidates.append(os.getcwd())
# canonicalize and insert
for p in candidates:
    if p and os.path.isdir(p):
        p_abs = os.path.abspath(p)
        if p_abs not in sys.path:
            sys.path.insert(0, p_abs)

from src.data_ingest import load_prices, load_production
from src.simulation import simulate_direct_market, what_if_digital_access
from src.simulation import summarize_impact
from src.ensemble import simple_average
from src.models.utils import load_obj
from src.train_manager import start_training, get_jobs
import os
import numpy as np


def main():
    if st is None:
        print("Streamlit is not installed. Run: pip install -r requirements.txt")
        return
    st.title("Agri Forecast — Synthetic Market Explorer")
    try:
        prices = load_prices()
        prod = load_production()
    except FileNotFoundError as e:
        st.error(f"Data not found: {e}")
        st.write("Run: python -m src.synthetic_data --out_dir data/processed")
        return

    crop = st.selectbox("Crop", sorted(prices["crop"].unique()))
    district = st.selectbox("District", sorted(prices["district"].unique()))
    days = st.slider("Days to show", min_value=30, max_value=365, value=120)

    subset = prices[(prices["crop"] == crop) & (prices["district"] == district)].copy()
    subset = subset.sort_values("date").tail(days)

    st.subheader(f"Price series — {crop} in {district}")
    st.line_chart(subset.set_index("date")["price"])

    st.subheader("Simulation: direct market vs base")
    # interactive what-if controls
    st.markdown("Adjust scenario parameters below to estimate farmer impact:")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        margin_reduction = st.slider("Middlemen margin reduction (fraction)", 0.0, 1.0, 0.2)
    with col_b:
        cost_change = st.slider("Production cost change (fraction)", -0.5, 0.5, 0.0)
    with col_c:
        show_cumulative = st.checkbox("Show cumulative KPIs", value=True)

    sim = simulate_direct_market(subset, margin_reduction=margin_reduction, cost_percent_change=cost_change)

    # price comparison
    st.markdown("**Price: baseline vs direct-market scenario**")
    st.line_chart(sim.set_index("date")[[] + ["price_base", "price_direct"]])

    st.subheader("What-if: digital access adoption")
    adoption = st.slider("Adoption rate", 0.0, 1.0, 0.5)
    premium = st.slider("Price premium for adopters", 0.0, 0.2, 0.05)
    sim2 = what_if_digital_access(subset, adoption_rate=adoption, premium_if_adopt=premium)
    st.line_chart(sim2.set_index("date")["price_effective"])    

    # Forecasting section
    st.subheader("Forecasts")
    forecast_horizon = st.number_input("Forecast days", min_value=1, max_value=30, value=7)
    st.markdown("Choose which models to include in forecasting/evaluation:")
    use_xgb = st.checkbox("Use XGBoost / RandomForest", value=True)
    use_arima = st.checkbox("Use ARIMA / Naive", value=True)
    use_lstm = st.checkbox("Use LSTM / MLP fallback", value=True)

    preds = []
    labels = []
    # try loading models if present
    model_paths = {
        "xgb": f"models/xgb_{district}_{crop}.joblib",
        "arima": f"models/arima_{district}_{crop}.joblib",
        "lstm": f"models/lstm_{district}_{crop}.joblib",
    }
    latest_prices = subset.sort_values("date")["price"].values
    for name, path in model_paths.items():
        # skip models based on user selection
        if name == "xgb" and not use_xgb:
            continue
        if name == "arima" and not use_arima:
            continue
        if name == "lstm" and not use_lstm:
            continue
        if os.path.exists(path):
            try:
                obj = load_obj(path)
            except Exception:
                obj = None
            if obj is None:
                continue
            if name == "xgb":
                try:
                    # XGBModel saved as object
                    pred = obj.predict(subset[[c for c in subset.columns if c.startswith("price_lag_") or c.startswith("price_roll")]].dropna().tail(forecast_horizon).values)
                except Exception:
                    continue
            elif name == "arima":
                try:
                    pred = obj.predict(steps=forecast_horizon)
                except Exception:
                    continue
            elif name == "lstm":
                try:
                    wrapper = obj
                    # wrapper may be either {'scaler': scaler, 'model': keras_model}
                    # or a fallback {'scaler': scaler, 'model': sklearn_model, 'window': window}
                    if isinstance(wrapper, dict) and "scaler" in wrapper:
                        scaler = wrapper.get("scaler")
                        model = wrapper.get("model")
                        window = wrapper.get("window")
                        if window is None:
                            # try keras-style model
                            try:
                                window = int(model.input_shape[0])
                            except Exception:
                                # fallback to default
                                window = 14
                        seq = latest_prices[-window:].reshape(-1, 1)
                        s = scaler.transform(seq).ravel()
                        if hasattr(model, "predict"):
                            # sklearn MLPRegressor expects 2D flattened input
                            if wrapper.get("window") is not None:
                                X_flat = []
                                for i in range(forecast_horizon):
                                    x_in = np.concatenate([s[i:] if i > 0 else s, np.zeros(max(0, i))])[-window:]
                                    X_flat.append(x_in)
                                X_flat = np.array(X_flat)
                                pred = model.predict(X_flat)
                            else:
                                # assume keras model: build 3D inputs
                                X = []
                                for i in range(forecast_horizon):
                                    x_in = np.concatenate([s[i:] if i > 0 else s, np.zeros(max(0, i))])[-window:]
                                    X.append(x_in)
                                X = np.array(X).reshape((len(X), window, 1))
                                pred = model.predict(X).ravel()
                        else:
                            continue
                    else:
                        # older non-dict model — try keras model interface
                        model = obj
                        window = model.input_shape[0]
                        seq = latest_prices[-window:].reshape(-1, 1)
                        # no scaler available — predict directly
                        X = []
                        for i in range(forecast_horizon):
                            x_in = np.concatenate([seq.ravel()[i:] if i > 0 else seq.ravel(), np.zeros(max(0, i))])[-window:]
                            X.append(x_in)
                        X = np.array(X).reshape((len(X), window, 1))
                        pred = model.predict(X).ravel()
                except Exception:
                    continue
            preds.append(np.array(pred).ravel())
            labels.append(name)

    if preds:
        ens = simple_average(preds)
        df_fore = pd.DataFrame({
            **{lbl: p for lbl, p in zip(labels, preds)},
            "ensemble": ens,
        })
        df_fore.index = pd.RangeIndex(start=1, stop=1 + len(ens))
        st.line_chart(df_fore)
    else:
        st.info("No trained models found in models/ — train models with the provided training scripts to see forecasts")

    # Evaluate models on a holdout window
    st.subheader("Evaluate models on recent holdout")
    holdout_days = st.number_input("Holdout days for evaluation", min_value=1, max_value=90, value=14)
    if st.button("Predict now and evaluate"):
        # prepare features for evaluation
        from src.features import create_lag_features
        from src.ensemble import evaluate_mae

        df_feat = create_lag_features(prices[(prices["district"] == district) & (prices["crop"] == crop)].sort_values("date"))
        # drop rows without lag features
        eval_df = df_feat.dropna(subset=[c for c in df_feat.columns if c.startswith("price_lag_")])
        if eval_df.empty or len(eval_df) <= holdout_days:
            st.warning("Not enough data to evaluate — increase data or reduce holdout days")
        else:
            train_df = eval_df.iloc[:-holdout_days]
            holdout_df = eval_df.iloc[-holdout_days:]
            truths = holdout_df["price"].values
            model_preds = {}
            # XGB / RF
            xgb_path = model_paths["xgb"]
            if use_xgb and os.path.exists(xgb_path):
                try:
                    model = load_obj(xgb_path)
                    X_hold = holdout_df[[c for c in holdout_df.columns if c.startswith("price_lag_") or c.startswith("price_roll")]]
                    p = model.predict(X_hold.values)
                    model_preds["xgb"] = p
                except Exception as e:
                    st.warning(f"XGB prediction failed: {e}")
            # ARIMA/naive
            arima_path = model_paths["arima"]
            if use_arima and os.path.exists(arima_path):
                try:
                    armodel = load_obj(arima_path)
                    p = armodel.predict(steps=holdout_days)
                    model_preds["arima"] = p
                except Exception as e:
                    st.warning(f"ARIMA prediction failed: {e}")
            # LSTM / MLP fallback
            lstm_path = model_paths["lstm"]
            if use_lstm and os.path.exists(lstm_path):
                try:
                    wrapper = load_obj(lstm_path)
                    if isinstance(wrapper, dict) and "scaler" in wrapper:
                        scaler = wrapper.get("scaler")
                        model = wrapper.get("model")
                        window = wrapper.get("window") or 14
                        seq_all = prices[(prices["district"] == district) & (prices["crop"] == crop)].sort_values("date")["price"].values
                        # build holdout windows from the last window positions
                        seq = seq_all[-(holdout_days + window):]
                        if len(seq) < window + 1:
                            raise ValueError("Not enough history for LSTM/MLP prediction")
                        s = scaler.transform(seq.reshape(-1, 1)).ravel()
                        X_flat = []
                        for i in range(holdout_days):
                            x_in = np.concatenate([s[i:i+window]])
                            X_flat.append(x_in)
                        X_flat = np.array(X_flat)
                        if hasattr(model, "predict"):
                            p = model.predict(X_flat)
                            model_preds["lstm"] = p
                except Exception as e:
                    st.warning(f"LSTM/MLP prediction failed: {e}")

            if not model_preds:
                st.info("No model predictions available for evaluation")
            else:
                # compute MAE per model
                rows = []
                preds_list = []
                for name, p in model_preds.items():
                    mae = evaluate_mae(truths, p)
                    rows.append({"model": name, "mae": float(mae)})
                    preds_list.append(p)
                # ensemble
                if len(preds_list) > 1:
                    ens = simple_average(preds_list)
                    mae_ens = evaluate_mae(truths, ens)
                    rows.append({"model": "ensemble", "mae": float(mae_ens)})
                st.table(pd.DataFrame(rows))
                # plot predictions vs truth
                plot_df = pd.DataFrame({"truth": truths})
                for name, p in model_preds.items():
                    plot_df[name] = p
                if len(preds_list) > 1:
                    plot_df["ensemble"] = ens
                plot_df.index = pd.RangeIndex(start=1, stop=1 + len(truths))
                st.line_chart(plot_df)

    # Display KPIs from simulation
    st.subheader("KPIs & Impact estimates")
    # aggregate baseline vs direct-market scenario for selected subset
    base_df = subset.copy()
    base_df["quantity"] = base_df.get("quantity", 1)
    # ensure necessary columns exist
    if "cost_per_unit" not in base_df.columns:
        base_df["cost_per_unit"] = base_df["price"] * 0.4
    impact_df = sim
    # compute simple totals
    total_rev_base = float(base_df["price"].mul(base_df["quantity"]).sum())
    total_rev_direct = float(impact_df["revenue_direct"].sum())
    total_profit_base = float(base_df["price"].sub(base_df["cost_per_unit"]).mul(base_df["quantity"]).sum())
    total_profit_direct = float(impact_df["profit_direct"].sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total revenue (base)", f"{total_rev_base:,.0f}")
    k2.metric("Total revenue (scenario)", f"{total_rev_direct:,.0f}", delta=total_rev_direct - total_rev_base)
    k3.metric("Farmer profit (base)", f"{total_profit_base:,.0f}")
    k4.metric("Farmer profit (scenario)", f"{total_profit_direct:,.0f}", delta=total_profit_direct - total_profit_base)

    # show cumulative if requested
    if show_cumulative:
        cum = impact_df.set_index("date").sort_index()[["revenue_base", "revenue_direct", "profit_base", "profit_direct"]].cumsum()
        st.line_chart(cum)

    # aggregated impact across district/crop if user wants a summary
    if st.checkbox("Show district/crop impact summary", value=False):
        prices_all = prices.copy()
        # create scenario for all data
        scen_all = simulate_direct_market(prices_all, margin_reduction=margin_reduction, cost_percent_change=cost_change)
        summ = summarize_impact(prices_all, scen_all, groupby_cols=["district", "crop"])
        st.dataframe(summ.sort_values("pct_profit_change", ascending=False).head(50))

    st.subheader("Train models")
    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        if st.button("Queue XGBoost for selection"):
            job_id = start_training("xgb", district, crop)
            st.success(f"Queued XGBoost training (job id: {job_id})")
    with col2:
        if st.button("Queue ARIMA for selection"):
            job_id = start_training("arima", district, crop)
            st.success(f"Queued ARIMA training (job id: {job_id})")
    with col3:
        if st.button("Queue LSTM for selection"):
            job_id = start_training("lstm", district, crop)
            st.success(f"Queued LSTM training (job id: {job_id})")

    if st.button("Queue training for all combos (xgb+arima+lstm)"):
        # find combos and queue jobs
        combos = prices.groupby(["district", "crop"]).size().reset_index()[["district", "crop"]]
        count = 0
        for _, row in combos.iterrows():
            for mt in ["xgb", "arima", "lstm"]:
                start_training(mt, row["district"], row["crop"])
                count += 1
        st.success(f"Queued {count} training jobs")

    st.subheader("Training jobs")
    jobs = get_jobs()
    if jobs:
        job_df = pd.DataFrame(list(jobs.values()))
        st.table(job_df[["id", "model", "district", "crop", "status", "start_time", "end_time", "message"]].tail(20))
    else:
        st.info("No training jobs queued yet")


if __name__ == "__main__":
    main()
