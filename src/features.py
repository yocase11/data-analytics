"""Feature engineering for time series forecasting."""
import pandas as pd


def create_lag_features(df: pd.DataFrame, lag_days=(1, 7, 14)) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values("date")
    for lag in lag_days:
        df[f"price_lag_{lag}"] = df.groupby(["district", "crop"])["price"].shift(lag)
    df["price_roll7"] = df.groupby(["district", "crop"])["price"].transform(lambda x: x.rolling(7, min_periods=1).mean())
    return df
