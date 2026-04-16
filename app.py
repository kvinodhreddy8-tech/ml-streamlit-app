import streamlit as st
import numpy as np
import pickle

# Load model & scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Diabetes Prediction App")

st.write("Enter patient details:")

# Inputs
pregnancies = st.number_input("Pregnancies", 0, 20)
glucose = st.number_input("Glucose", 0, 200)
bp = st.number_input("Blood Pressure", 0, 150)
skin = st.number_input("Skin Thickness", 0, 100)
insulin = st.number_input("Insulin", 0, 900)
bmi = st.number_input("BMI", 0.0, 60.0)
dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0)
age = st.number_input("Age", 1, 100)

# Feature engineering (same as notebook)
bmi_log = np.log(bmi) if bmi > 0 else 0
age_group = int(age // 10)

# Prepare input
input_data = np.array([[pregnancies, glucose, bp, skin, insulin,
                        bmi, dpf, age, bmi_log, age_group]])

# Scale only required columns (same as notebook)
scale_cols = [1, 5, 7]  # Glucose, BMI, Age
input_data[:, scale_cols] = scaler.transform(input_data[:, scale_cols])

# Predict
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"High Risk of Diabetes (Probability: {prob:.2f})")
    else:
        st.success(f"Low Risk of Diabetes (Probability: {prob:.2f})")