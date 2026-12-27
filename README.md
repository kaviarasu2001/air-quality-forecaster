# Air Quality Forecaster (Coimbatore)

Forecasts modelled PM2.5 24 hours ahead and shows the recent trend with a simple health tip.

**Live demo:** https://kaviarasu-air-quality-forecaster.streamlit.app/

## Data
Hourly air-quality and weather data from [Open-Meteo](https://open-meteo.com/) (CC BY 4.0, non-commercial use), Jan 2023 to Dec 2026. The PM2.5 values come from atmospheric models (CAMS), **not from a ground sensor**, so this forecasts modelled air quality.

## Approach
1. Features known at time t: PM2.5 lags (1 to 168 hours), rolling means and standard deviation, weather, and calendar fields. The target is PM2.5 at t + 24 hours.
2. Time-ordered split with gaps: train Jan 2023 to Jun 2025, validation Jul to Dec 2025, test 2026. No random shuffling.
3. Compared Ridge and two Gradient Boosting models against two baselines ("same as now" and the 7-day same-hour average) on validation, then refit the best model and tested once.

## Results (test period, PM2.5 in ug/m3, average level 19.1)
| Model | MAE | RMSE |
|---|---|---|
| Ridge | 5.60 | 7.97 |
| Baseline: same as now | 5.78 | 8.67 |
| Baseline: 7-day same-hour average | 7.09 | 9.82 |

The model is 3.2% better than the best baseline on MAE. It beat "same as now" in 6 of 12 months, mainly higher-pollution months (Jan to Apr, Nov, Dec), and was about equal or slightly worse in cleaner months (May to Oct).

## Limitations
- Modelled data, not sensor readings; the gain over a simple baseline is modest.
- Training used reanalysis weather, while the app uses forecast-API weather, so small differences are possible.
- The health tips are simple bands, not medical advice.

Weather data by Open-Meteo.com

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```
