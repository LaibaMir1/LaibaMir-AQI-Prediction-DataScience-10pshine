"""Shared feature code for training, forecasting and the dashboard.

Every feature for a row uses only that day and earlier. The target is the AQI
one, two or three days later, so the model never sees the value it predicts.
"""

import pandas as pd

HORIZONS = (1, 2, 3)

FEATURES = [
    "pm2_5", "pm10", "no2", "so2", "co", "o3",
    "temperature", "humidity", "precipitation",
    "month", "day_of_week", "is_weekend",
    "aqi", "aqi_change_rate", "aqi_rolling_3d", "aqi_rolling_7d",
]


def build_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Add calendar and AQI trend features to a daily table."""
    df = daily.copy()
    df.columns = [c.lower().replace(".", "_") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Forward fill only, so gaps are never filled from later days
    df[["temperature", "humidity"]] = df[["temperature", "humidity"]].ffill()
    df["precipitation"] = df["precipitation"].fillna(0)

    df["month"] = df["date"].dt.month
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["aqi_change_rate"] = df["aqi"].diff()
    df["aqi_rolling_3d"] = df["aqi"].rolling(3).mean()
    df["aqi_rolling_7d"] = df["aqi"].rolling(7).mean()
    return df


def make_supervised(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Pair each day's features with the AQI `horizon` days later."""
    out = df.copy()
    out["target"] = out["aqi"].shift(-horizon)
    return out.dropna(subset=FEATURES + ["target"]).reset_index(drop=True)


def split_by_time(df: pd.DataFrame, horizon: int, test_share: float = 0.2):
    """Oldest days train, newest days test, with a gap so no target overlaps."""
    cut = int(len(df) * (1 - test_share))
    return df.iloc[: cut - horizon], df.iloc[cut:]
