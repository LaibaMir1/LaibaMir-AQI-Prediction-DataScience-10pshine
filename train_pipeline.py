"""Train and evaluate Karachi AQI forecasts for 1, 2 and 3 days ahead.

Models are chosen by cross-validation inside the training period. The newest
20% of days are used once, to report the final scores.
"""

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import FEATURES, HORIZONS, build_features, make_supervised, split_by_time

DATA_PATH = "karachi_daily_aqi_weather.csv"
MODEL_PATH = "models/aqi_forecast_models.pkl"


def candidates():
    return {
        "XGBoost": XGBRegressor(
            objective="reg:squarederror", n_estimators=300, learning_rate=0.05,
            max_depth=6, random_state=42, eval_metric="rmse"),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    }


def scores(actual, predicted):
    return {
        "MAE_test": round(mean_absolute_error(actual, predicted), 2),
        "RMSE_test": round(float(np.sqrt(mean_squared_error(actual, predicted))), 2),
        "R2_test": round(r2_score(actual, predicted), 3),
    }


def main():
    df = build_features(pd.read_csv(DATA_PATH))
    print(f"Days: {len(df)} | {df['date'].min().date()} to {df['date'].max().date()}")

    rows, bundle = [], {"features": FEATURES, "models": {}}
    for h in HORIZONS:
        data = make_supervised(df, h)
        train, test = split_by_time(data, h)
        folds = TimeSeriesSplit(n_splits=5, gap=h)

        cv, fitted = {}, {}
        for name, model in candidates().items():
            cv[name] = -cross_val_score(
                model, train[FEATURES], train["target"],
                cv=folds, scoring="neg_mean_absolute_error").mean()
            fitted[name] = model.fit(train[FEATURES], train["target"])
        best = min(cv, key=cv.get)

        for name, model in fitted.items():
            rows.append({"Days_ahead": h, "Model": name, "MAE_cv": round(cv[name], 2),
                         **scores(test["target"], model.predict(test[FEATURES])),
                         "Selected": name == best})
        rows.append({"Days_ahead": h, "Model": "Baseline (same as today)", "MAE_cv": None,
                     **scores(test["target"], test["aqi"]), "Selected": False})

        # Refit the chosen model on every day before saving it
        final = candidates()[best].fit(data[FEATURES], data["target"])
        bundle["models"][h] = {"name": best, "model": final}

    results = pd.DataFrame(rows)
    os.makedirs("models", exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    results.to_csv("models/model_comparison.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
