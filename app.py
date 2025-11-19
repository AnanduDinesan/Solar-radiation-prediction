
import numpy as np
import datetime
import requests
import pandas as pd
from flask import Flask, jsonify, render_template
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load("solar_model.pkl")

LAT = 10.1004
LON = 76.357


# -----------------------------
# CYCLICAL ENCODING FUNCTIONS
# -----------------------------
def cyclical_encode_hour(hour):
    return np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)

def cyclical_encode_month(month):
    return np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)

def cyclical_encode_wind_dir(wd):
    rad = np.deg2rad(wd)
    return np.sin(rad), np.cos(rad)


# -----------------------------
# FRONTEND ROUTE
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/prediction")
def prediction_page():
    return render_template("prediction.html")

# -----------------------------
# FETCH FROM OPEN-METEO
# -----------------------------
def fetch_openmeteo():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT,
        "longitude": LON,
        "hourly": "temperature_2m,precipitation,surface_pressure,wind_speed_10m,wind_direction_10m",
        "timezone": "Asia/Kolkata"
    }

    resp = requests.get(url, params=params)
    resp.raise_for_status()
    data = resp.json()

    hourly = data.get("hourly", {})
    df = pd.DataFrame(hourly)

    df["time"] = pd.to_datetime(df["time"])
    df["time"] = df["time"].dt.tz_localize("Asia/Kolkata")

    df = df.set_index("time")

    # Select next 24 hours
    now = pd.Timestamp.now(tz="Asia/Kolkata")
    df = df[df.index >= now].iloc[:24]

    return df


# -----------------------------
# PREDICT USING OPEN-METEO
# -----------------------------
@app.route("/predict_future", methods=["GET"])
def predict_future():
    df = fetch_openmeteo()

    results = []

    for ts, row in df.iterrows():
        HR = ts.hour
        MO = ts.month

        # Skip nighttime hours — model trained only on 6..17
        if not (6 <= HR <= 17):
            continue

        # Prepare variables in the SAME format used in training
        T2M = float(row["temperature_2m"])
        PRECTOTCORR = float(row["precipitation"])
        PS = float(row["surface_pressure"]) / 10   # Convert hPa → kPa
        WS10M = float(row["wind_speed_10m"])
        WD10M = float(row["wind_direction_10m"])

        # ---- Encoding ----
        HR_sin, HR_cos = cyclical_encode_hour(HR)
        MO_sin, MO_cos = cyclical_encode_month(MO)
        WD_sin, WD_cos = cyclical_encode_wind_dir(WD10M)

        # Feature vector (same order as model training)
        X = [
            T2M, PRECTOTCORR, WS10M, PS,
            HR_sin, HR_cos, MO_sin, MO_cos, WD_sin, WD_cos
        ]

        pred = round(model.predict([X])[0], 2)

        results.append({
            "datetime": ts.strftime("%Y-%m-%d %H:%M"),
            "temperature": T2M,
            "pressure": round(PS, 2),
            "wind_speed": WS10M,
            "wind_direction": WD10M,
            "precipitation": PRECTOTCORR,
            "predicted_radiation": pred
        })

    return jsonify(results)


if __name__ == "__main__":
    app.run(debug=True)
