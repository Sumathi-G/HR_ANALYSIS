import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page Configuration
st.set_page_config(page_title="C:\Users\admin\OneDrive\Desktop\HR_ANALYSIS\HRmodel.h5",layout="centered")

st.title("HR Attrition Prediction App")
st.write("Predict whether an employee is likely to leave the company.")

# Load Model
model = joblib.load("hr_attrition_model.pkl")

# User Inputs
age = st.number_input("Age", 18, 60, 25)
monthly_income = st.number_input("Monthly Income", 1000, 50000, 10000)
years_at_company = st.number_input("Years at Company", 0, 40, 5)
job_satisfaction = st.slider("Job Satisfaction (1-4)", 1, 4, 3)
work_life_balance = st.slider("Work Life Balance (1-4)", 1, 4, 3)

# Create DataFrame
input_data = pd.DataFrame({
    "Age": [age],
    "MonthlyIncome": [monthly_income],
    "YearsAtCompany": [years_at_company],
    "JobSatisfaction": [job_satisfaction],
    "WorkLifeBalance": [work_life_balance]
})

# Prediction
if st.button("Predict Attrition"):

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        st.error("The employee is likely to leave the company.")
    else:
        st.success("The employee is likely to stay in the company.")