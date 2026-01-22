import streamlit as st
import numpy as np
import joblib
import os

# Load model and scaler
model_path = os.path.join("model", "breast_cancer_model.pkl")
scaler_path = os.path.join("model", "scaler.pkl")

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

st.set_page_config(page_title="Breast Cancer Prediction System")

st.title("🩺 Breast Cancer Prediction System")
st.write("This system predicts whether a tumor is **Benign** or **Malignant**.")
st.write("⚠️ For educational purposes only.")

# Input fields
radius = st.number_input("Mean Radius")
texture = st.number_input("Mean Texture")
perimeter = st.number_input("Mean Perimeter")
area = st.number_input("Mean Area")
smoothness = st.number_input("Mean Smoothness")

if st.button("Predict"):
    input_data = np.array([[radius, texture, perimeter, area, smoothness]])
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)

    if prediction[0] == 0:
        st.success("Prediction: **Malignant**")
    else:
        st.success("Prediction: **Benign**")
