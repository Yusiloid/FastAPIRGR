from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# Загрузка модели и scaler
model = load_model('diabetes_model.h5')
scaler = joblib.load('scaler.pkl')

app = FastAPI(title="Diabetes Prediction API")


class DiabetesInput(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float


@app.post("/predict")
def predict(data: DiabetesInput):
    features = np.array([[
        data.Pregnancies,
        data.Glucose,
        data.BloodPressure,
        data.SkinThickness,
        data.Insulin,
        data.BMI,
        data.DiabetesPedigreeFunction,
        data.Age
    ]])

    features_scaled = scaler.transform(features)
    prob = model.predict(features_scaled)[0][0]
    prediction = (prob > 0.441).astype(int)

    return {
        "prediction": int(prediction),
        "probability": float(prob),
        "diagnosis": "Diabetes" if prediction == 1 else "No Diabetes"
    }


@app.get("/")
def root():
    return {"message": "Diabetes Prediction API is running!"}