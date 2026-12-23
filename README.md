# Karachi AQI Predictor

Forecasts Karachi's Air Quality Index (AQI) up to 3 days ahead, retrains daily with GitHub Actions, and shows the results in a Streamlit dashboard.

**[Open the dashboard](https://laibamir-aqi-prediction-datascience-10pshine-ecdguvxp6xmnqe2uv.streamlit.app/)** (if it's asleep, click the wake-up button and wait about a minute)

![Which inputs drive the next-day forecast](models/shap_summary_bar.png)

## Results

Scores are for the newest 20% of days, which the models never saw in training. Lower MAE is better.

| Forecast | Model | MAE | R² | MAE if you assume "same as today" |
|---|---|---|---|---|
| 1 day ahead | Random Forest | **8.4** | **0.77** | 12.7 |
| 2 days ahead | Random Forest | 14.4 | 0.37 | 16.7 |
| 3 days ahead | Random Forest | 15.4 | 0.30 | 18.9 |

The next-day forecast cuts the error by about a third. Days 2 and 3 are only a rough guide.

### Why an earlier version reported R² 0.9545

The first version of this project predicted the *same day's* AQI from rolling averages that already included it, and split the data at random. That leaked the answer into the inputs. This version:

- predicts the AQI 1, 2 or 3 days later, using only data available on the day of the forecast
- trains on older days and tests on newer ones, with a gap so they don't overlap
- compares XGBoost, Random Forest and Ridge by time-ordered cross-validation, not by test score
- has tests in `tests/` that fail if future data reaches the features

## How it works

1. `fetch_karachi_data.py` downloads air quality and weather data from Open-Meteo and saves daily averages.
2. `features.py` builds 16 features: pollutants, weather, calendar and recent AQI trend.
3. `train_pipeline.py` compares the models and saves the best one for each forecast day.
4. `explain.py` creates the SHAP plots.
5. `forecast.py` predicts today and the next two days from the last complete day.
6. `app.py` shows the data, model scores, a manual predictor and the forecast.

GitHub Actions runs step 1 hourly, and the tests and steps 3 and 4 daily. The dashboard can also read its data from a Hopsworks Feature Store, and uses the CSV file if that isn't available. `colab_pipeline.py` and `REPORT.md` describe the first version.

## Run it

```bash
git clone https://github.com/LaibaMir1/LaibaMir-AQI-Prediction-DataScience-10pshine.git
cd LaibaMir-AQI-Prediction-DataScience-10pshine
pip install -r requirements.txt
python train_pipeline.py
streamlit run app.py
```

Hopsworks is optional. To use it, add `HOPSWORKS_API_KEY` and `HOPSWORKS_HOST` to `.streamlit/secrets.toml`. Never commit that file.

## Limits

- One city, with data since January 2024
- Open-Meteo values are model estimates, not readings from a local monitor
- Not for health decisions; follow official air quality advice

## Author

Laiba Mir, built during the 10Pearls Shine Internship Program · [LinkedIn](https://www.linkedin.com/in/laiba-mir-6b363924a)
