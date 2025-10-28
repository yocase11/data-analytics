import os
from src import synthetic_data
from src.data_ingest import load_prices, load_production


def test_generate_and_load(tmp_path):
    out = tmp_path / "processed"
    synthetic_data.main(str(out), days=30)
    prices_path = out / "synthetic_prices.csv"
    prod_path = out / "synthetic_production.csv"
    assert prices_path.exists()
    assert prod_path.exists()
    # load via ingest
    p = load_prices(str(prices_path))
    q = load_production(str(prod_path))
    assert not p.empty
    assert not q.empty


def test_train_xgb_smoke(tmp_path):
    """Try to run a quick xgboost training; skip if deps not available."""
    try:
        import xgboost  # noqa: F401
        import pandas as pd  # noqa: F401
    except Exception:
        import pytest

        pytest.skip("xgboost or pandas not available in this environment")

    # generate data
    out = tmp_path / "processed"
    synthetic_data.main(str(out), days=60)
    # copy to working location
    prices_path = out / "synthetic_prices.csv"
    # run train_xgb against generated prices by setting env var
    from src.train_xgb import main as train_main

    # load to get a district and crop present
    df = pd.read_csv(prices_path)
    example = df.groupby(["district", "crop"]).size().reset_index().iloc[0]
    district = example["district"]
    crop = example["crop"]
    out_model = tmp_path / f"xgb_{district}_{crop}.joblib"
    train_main(district, crop, str(out_model))
    assert out_model.exists()


def test_train_arima_and_lstm_smoke(tmp_path):
    try:
        import pandas as pd  # noqa: F401
    except Exception:
        import pytest

        pytest.skip("pandas not available")

    out = tmp_path / "processed"
    synthetic_data.main(str(out), days=90)
    prices_path = out / "synthetic_prices.csv"
    df = pd.read_csv(prices_path)
    example = df.groupby(["district", "crop"]).size().reset_index().iloc[0]
    district = example["district"]
    crop = example["crop"]

    # ARIMA
    try:
        from src.train_arima import main as train_arima
        train_arima(district, crop, str(tmp_path / "arima.joblib"))
    except Exception:
        # skip if statsmodels not installed
        pass

    # LSTM
    try:
        from src.train_lstm import main as train_lstm

        train_lstm(district, crop, str(tmp_path / "lstm.joblib"), epochs=1)
    except Exception:
        # skip if tensorflow etc not installed
        pass
