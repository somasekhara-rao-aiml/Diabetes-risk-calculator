
import streamlit as st
import pandas as pd
import joblib

st.title("Diabetes Risk Screening Assistant")
st.write("Educational machine-learning screening prototype.")

logistic_model = joblib.load("logistic_model.pkl")
forest_model = joblib.load("random_forest_model.pkl")

glucose = st.number_input("Glucose", min_value=0.0, value=120.0)
bmi = st.number_input("BMI", min_value=0.0, value=25.0)
age = st.number_input("Age", min_value=1, value=30)
bp = st.number_input("Blood Pressure", min_value=0.0, value=70.0)

model_name = st.selectbox(
    "Select Model",
    ["Logistic Regression", "Random Forest"]
)

if st.button("Predict"):
    data = pd.DataFrame(
        [[glucose, bmi, age, bp]],
        columns=["Glucose", "BMI", "Age", "BloodPressure"]
    )

    model = logistic_model if model_name == "Logistic Regression" else forest_model

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1] * 100

    st.write("Model prediction:", prediction)
    st.write(f"Model-estimated probability of Outcome 1: {probability:.2f}%")

st.warning("This is an educational prototype, not a medical diagnosis.")
