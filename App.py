import streamlit as st
import pickle
import pandas as pd

# Page setup
st.set_page_config(page_title="Employee Attrition Predictor", layout="centered")

# Trained Pipeline model load karein
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        return pickle.load(f)

model = load_model()

# Title
st.markdown("<h2 style='text-align: center;'>Employee Attrition Predictor</h2>", unsafe_allow_html=True)

# Input fields (Exact aapki image jaise)
age = st.number_input("Age", min_value=18, max_value=65, value=None, placeholder="e.g. 30")
monthly_income = st.number_input("Monthly Income", min_value=0.0, value=None, placeholder="e.g. 5000")
over_time = st.selectbox("OverTime", ["Yes", "No"], index=None, placeholder="Select OverTime")
business_travel = st.selectbox(
    "Business Travel", 
    ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], 
    index=None, 
    placeholder="Select Travel Frequency"
)
gender = st.selectbox("Gender", ["Male", "Female"], index=None, placeholder="Select Gender")
marital_status = st.selectbox(
    "Marital Status", 
    ["Single", "Married", "Divorced"], 
    index=None, 
    placeholder="Select Marital Status"
)

# Predict button (Full width blue style)
if st.button("Predict", type="primary", use_container_width=True):
    # Check karein ki saari fields bhari gayi hain
    if None in [age, monthly_income, over_time, business_travel, gender, marital_status]:
        st.warning("Please fill in all the fields before predicting.")
    else:
        # DataFrame banayein
        input_data = pd.DataFrame([{
            'Age': int(age),
            'MonthlyIncome': float(monthly_income),
            'OverTime': over_time,
            'BusinessTravel': business_travel,
            'Gender': gender,
            'MaritalStatus': marital_status
        }])

        # Prediction
        prediction = model.predict(input_data)[0]

        if prediction == 1 or prediction == 'Yes':
            st.error("Prediction: Yes (The employee is likely to leave the job)")
        else:
            st.success("Prediction: No (The employee is likely to stay in the job)")
