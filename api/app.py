from fastapi import FastAPI
import joblib
import numpy as np
import pandas as pd
import os
import datetime

app = FastAPI()

model = joblib.load("models/model.pkl")

os.makedirs("logs", exist_ok=True)

@app.post("/predict")
def predict(features: list):

    features_array = np.array(features).reshape(1, -1)

    prediction = model.predict(features_array)[0]
    probability = model.predict_proba(features_array)[0][1]

    log_entry = {
        "timestamp": datetime.datetime.now(),
        "prediction": int(prediction),
        "probability": float(probability)
    }

    pd.DataFrame([log_entry]).to_csv(
        "logs/predictions.csv",
        mode="a",
        header=not os.path.exists("logs/predictions.csv"),
        index=False
    )

    return {
        "prediction": int(prediction),
        "confidence": float(probability)
    }