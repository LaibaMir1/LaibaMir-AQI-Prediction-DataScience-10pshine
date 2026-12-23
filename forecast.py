"""Forecast Karachi's AQI for the next 3 days from recent observed data."""

from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import requests

from features import FEATURES, HORIZONS, build_features

LAT, LON, TZ = 24.8607, 67.0011, "Asia/Karachi"
MODEL_PATH = "models/aqi_forecast_models.pkl"


def _hourly(url, fields, forecast_days):
    response = requests.get(url, timeout=60, params={
        "latitude": LAT, "longitude": LON, "timezone": TZ,
        "hourly": ",".join(fields), "past_days": 14, "forecast_days": forecast_days})
    response.raise_for_status()
    df = pd.DataFrame(response.json()["hourly"])
    df["date"] = pd.to_datetime(df.pop("time")).dt.normalize()
    return df.rename(columns=fields)


def fetch_recent():
    """Daily air quality and weather for the last 14 days, plus the weather outlook."""
    air = _hourly("https://air-quality-api.open-meteo.com/v1/air-quality", {
        "pm2_5": "pm2_5", "pm10": "pm10", "nitrogen_dioxide": "no2",
        "sulphur_dioxide": "so2", "carbon_monoxide": "co", "ozone": "o3",
        "us_aqi": "aqi"}, 1).groupby("date").mean()
    weather = _hourly("https://api.open-meteo.com/v1/forecast", {
        "temperature_2m": "temperature", "relative_humidity_2m": "humidity",
        "precipitation": "precipitation"}, 4).groupby("date").agg(
        {"temperature": "mean", "humidity": "mean", "precipitation": "sum"})
    return air, weather


def category(aqi):
    for limit, name in ((50, "Good"), (100, "Moderate"),
                        (150, "Unhealthy for Sensitive Groups"),
                        (200, "Unhealthy"), (300, "Very Unhealthy")):
        if aqi <= limit:
            return name
    return "Hazardous"


def generate_forecast(today=None):
    """Predict today and the next two days from the last complete day."""
    today = pd.Timestamp(today or datetime.now(ZoneInfo(TZ)).date())
    air, weather = fetch_recent()
    observed = air[air.index < today].join(weather, how="inner").reset_index()
    latest = build_features(observed).dropna(subset=FEATURES).iloc[[-1]]
    start = latest["date"].iloc[0]
    if start != today - pd.Timedelta(days=1):
        raise RuntimeError(f"Latest complete data is from {start.date()}, so it is too old to forecast")

    models = joblib.load(MODEL_PATH)["models"]
    rows = []
    for h in HORIZONS:
        day = start + pd.Timedelta(days=h)
        aqi = max(0.0, float(models[h]["model"].predict(latest[FEATURES])[0]))
        outlook = weather.loc[day]
        rows.append({
            "date": day.strftime("%Y-%m-%d"), "day": day.strftime("%A"),
            "days_ahead": h, "predicted_aqi": round(aqi, 1), "category": category(aqi),
            "temperature": round(outlook["temperature"], 1),
            "humidity": round(outlook["humidity"], 1),
            "precipitation": round(outlook["precipitation"], 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(generate_forecast().to_string(index=False))
