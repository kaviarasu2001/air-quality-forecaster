import joblib
import pandas as pd
import requests
import streamlit as st

LAT, LON, CITY = 11.0168, 76.9558, "Coimbatore"
TZ = "Asia/Kolkata"
H = 24

st.set_page_config(page_title=f"{CITY} PM2.5 Forecast")
st.title(f"{CITY}: 24-hour PM2.5 forecast")
st.caption("This forecasts modelled PM2.5 (CAMS data via Open-Meteo), not readings from a ground sensor. "
           "It is a learning project and not health advice.")


@st.cache_resource
def load_bundle():
    return joblib.load("aq_model.joblib")


@st.cache_data(ttl=1800)
def fetch_recent():
    aq = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", params={
        "latitude": LAT, "longitude": LON, "hourly": "pm2_5,pm10,us_aqi",
        "past_days": 10, "forecast_days": 1, "timezone": TZ}, timeout=60)
    aq.raise_for_status()
    wx = requests.get("https://api.open-meteo.com/v1/forecast", params={
        "latitude": LAT, "longitude": LON,
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,surface_pressure",
        "past_days": 10, "forecast_days": 1, "timezone": TZ}, timeout=60)
    wx.raise_for_status()
    df = pd.DataFrame(aq.json()["hourly"]).merge(pd.DataFrame(wx.json()["hourly"]), on="time")
    df["time"] = pd.to_datetime(df["time"])
    return df.set_index("time").sort_index()


def build_features(d):
    d = d.asfreq("h").interpolate(limit=6)
    feat = d[["pm2_5", "pm10", "us_aqi", "temperature_2m", "relative_humidity_2m",
              "wind_speed_10m", "precipitation", "surface_pressure"]].copy()
    for lag in [1, 2, 3, 6, 12, 24, 48, 72, 168]:
        feat[f"pm25_lag{lag}"] = d["pm2_5"].shift(lag)
    feat["pm25_mean24"] = d["pm2_5"].rolling(24).mean()
    feat["pm25_mean168"] = d["pm2_5"].rolling(168).mean()
    feat["pm25_std24"] = d["pm2_5"].rolling(24).std()
    feat["rain_sum24"] = d["precipitation"].rolling(24).sum()
    target_time = d.index + pd.Timedelta(hours=H)
    feat["hour"] = target_time.hour
    feat["dow"] = target_time.dayofweek
    feat["month"] = target_time.month
    return d, feat


def band(v):
    if v <= 12:
        return "Low", "Air quality is likely good. Normal outdoor activity is fine."
    if v <= 35.4:
        return "Moderate", "Acceptable for most people. Unusually sensitive people may want to limit long outdoor exertion."
    if v <= 55.4:
        return "High for sensitive groups", "People with asthma, heart or lung conditions, children, and older adults may want to reduce long outdoor exertion."
    return "High", "Consider limiting prolonged outdoor activity, especially for sensitive groups."


try:
    raw = fetch_recent()
except Exception as e:
    st.error(f"Could not fetch data from Open-Meteo right now ({type(e).__name__}). Please try again later.")
    st.stop()

bundle = load_bundle()
model, fcols = bundle["model"], bundle["features"]

now = pd.Timestamp.now(tz=TZ).tz_localize(None).floor("h")
d, feat = build_features(raw[raw.index <= now])
valid = feat[fcols].dropna()
if valid.empty:
    st.error("Not enough recent data to build a forecast right now.")
    st.stop()

t0 = valid.index[-1]
current = float(d.loc[t0, "pm2_5"])
forecast = max(float(model.predict(valid.iloc[[-1]])[0]), 0.0)
t1 = t0 + pd.Timedelta(hours=H)

c1, c2 = st.columns(2)
c1.metric(f"Modelled PM2.5 now ({t0:%d %b %H:%M})", f"{current:.1f} µg/m³")
c2.metric(f"Forecast for {t1:%d %b %H:%M}", f"{forecast:.1f} µg/m³", f"{forecast - current:+.1f}")

label, tip = band(forecast)
st.subheader(f"Forecast level: {label}")
st.write(tip)
st.caption("Simple bands loosely based on US EPA PM2.5 categories. Check official guidance for health decisions.")

st.subheader("Last 7 days")
st.line_chart(d["pm2_5"].loc[t0 - pd.Timedelta(days=7):t0].rename("PM2.5 (µg/m³, modelled)"))
st.write(f"For comparison, a 'same as now' forecast would say **{current:.1f} µg/m³**.")

with st.expander("About this model and its limits"):
    st.write(
        "Ridge regression on lagged PM2.5, weather, and calendar features, trained on hourly data from Jan 2023 to mid-2026 "
        "and tested on Jan to Dec 2026. Test MAE was 5.60 µg/m³ vs 5.78 for a 'same as now' baseline "
        "(average level 19.1 µg/m³), a 3.2% improvement. The model beat the baseline in 6 of 12 months, "
        "mainly the higher-pollution months; in cleaner months it was about equal or slightly worse. "
        "Training used reanalysis weather, while this app uses forecast-API weather, so small differences are possible.")

st.markdown("[Weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0)")
