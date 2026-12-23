import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from features import FEATURES, HORIZONS, build_features, make_supervised, split_by_time

RAW = pd.read_csv(Path(__file__).resolve().parents[1] / "karachi_daily_aqi_weather.csv")


def test_features_do_not_use_future_days():
    changed = RAW.copy()
    numeric = [c for c in changed.columns if c != "date"]
    changed.loc[101:, numeric] = 9999.0
    a = build_features(RAW)[FEATURES].iloc[:101].astype(float)
    b = build_features(changed)[FEATURES].iloc[:101].astype(float)
    pd.testing.assert_frame_equal(a, b)


def test_target_is_the_aqi_h_days_later():
    df = build_features(RAW)
    aqi = df.set_index("date")["aqi"]
    for h in HORIZONS:
        data = make_supervised(df, h)
        later = aqi.loc[data["date"] + pd.Timedelta(days=h)].to_numpy()
        np.testing.assert_allclose(data["target"], later)


def test_training_targets_end_before_the_test_period():
    df = build_features(RAW)
    for h in HORIZONS:
        train, test = split_by_time(make_supervised(df, h), h)
        assert train["date"].max() + pd.Timedelta(days=h) < test["date"].min()
