import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model


@st.cache_resource
def load_resources():
    model = load_model('diabetes_model.h5')
    scaler = joblib.load('scaler.pkl')
    return model, scaler


model, scaler = load_resources()

st.title("🩺 Diabetes Prediction")
st.write("Enter patient data to predict diabetes risk.")

Pregnancies = st.number_input("Pregnancies", min_value=0, value=2)
Glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
BloodPressure = st.number_input("BloodPressure", min_value=0.0, value=70.0)
SkinThickness = st.number_input("SkinThickness", min_value=0.0, value=30.0)
Insulin = st.number_input("Insulin", min_value=0.0, value=80.0)
BMI = st.number_input("BMI", min_value=0.0, value=30.5)
DiabetesPedigreeFunction = st.number_input("Diabetes Pedigree Function", min_value=0.0, value=0.5, format="%.3f")
Age = st.number_input("Age", min_value=0, value=35)

if st.button("Predict"):
    features = np.array([[
        Pregnancies,
        Glucose,
        BloodPressure,
        SkinThickness,
        Insulin,
        BMI,
        DiabetesPedigreeFunction,
        Age
    ]])

    features_scaled = scaler.transform(features)
    prob = model.predict(features_scaled)[0][0]
    prediction = (prob > 0.441).astype(int)

    st.subheader("Result:")
    if prediction == 1:
        st.error(f"⚠️ High risk of diabetes (probability: {prob:.3f})")
    else:
        st.success(f"✅ Low risk of diabetes (probability: {prob:.3f})")