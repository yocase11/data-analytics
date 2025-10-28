"""Basic preprocessing utilities."""
import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.dropna(subset=["date", "district", "crop", "price"])
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"])
    return df


def scale_feature(series, scaler=None):
    arr = series.values.reshape(-1, 1)
    if scaler is None:
        scaler = StandardScaler()
        arr_t = scaler.fit_transform(arr)
        return arr_t.ravel(), scaler
    else:
        return scaler.transform(arr).ravel(), scaler
