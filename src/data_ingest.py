"""Load synthetic or raw datasets and provide utilities to query them."""
import pandas as pd
import os


def load_prices(path="data/processed/synthetic_prices.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def load_production(path="data/processed/synthetic_production.csv"):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)
