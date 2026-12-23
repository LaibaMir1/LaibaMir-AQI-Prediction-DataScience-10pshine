"""Create the SHAP plots for the next-day model."""

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from features import FEATURES, build_features, make_supervised, split_by_time

_, test = split_by_time(make_supervised(build_features(pd.read_csv("karachi_daily_aqi_weather.csv")), 1), 1)
model = joblib.load("models/aqi_forecast_models.pkl")["models"][1]["model"]
X = test[FEATURES]
if hasattr(model, "steps"):
    X = pd.DataFrame(model[:-1].transform(X), columns=FEATURES)
    model = model[-1]
values = shap.Explainer(model, X.sample(100, random_state=42))(X, **({"check_additivity": False} if hasattr(model, "feature_importances_") else {}))

for kind, path in (("bar", "models/shap_summary_bar.png"), ("dot", "models/shap_beeswarm.png")):
    shap.summary_plot(values.values, X, plot_type=kind, show=False)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
