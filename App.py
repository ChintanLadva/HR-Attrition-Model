import joblib
import pandas as pd
import streamlit as st

@st.cache_resource
def load_model():
    return joblib.load("HR_Deployement.pkl")


st.set_page_config(
    page_title="Employee Attrition Prediction",
    page_icon="",
    layout="centered"
)

st.title("Employee Attrition Prediction")
st.write("Enter employee details to predict whether the employee may leave the company.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("model.pkl file nahi mili. Please model.pkl ko streamlit_app.py ke same folder mein rakhein.")
    st.stop()
except Exception as e:
    st.error(f"Model load nahi ho paya: {e}")
    st.stop()

st.subheader("Employee Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=30,
        step=1
    )

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=0,
        value=5000,
        step=500
    )

    overtime = st.selectbox(
        "OverTime",
        options=["Yes", "No"]
    )

with col2:
    business_travel = st.selectbox(
        "Business Travel",
        options=["Travel_Rarely", "Travel_Frequently", "Non-Travel"]
    )

    gender = st.selectbox(
        "Gender",
        options=["Male", "Female"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        options=["Single", "Married", "Divorced"]
    )

if st.button("Predict Attrition", type="primary", use_container_width=True):
    # Keep the feature names and order identical to model training.
    input_data = pd.DataFrame([{
        "Age": age,
        "MonthlyIncome": monthly_income,
        "OverTime": overtime,
        "BusinessTravel": business_travel,
        "Gender": gender,
        "MaritalStatus": marital_status
    }])

    try:
        prediction = model.predict(input_data)[0]
        prediction_text = str(prediction).strip().lower()

        if prediction_text in ["yes", "1", "true"]:
            st.error("Prediction: YES — Employee may leave the company.")
        elif prediction_text in ["no", "0", "false"]:
            st.success("Prediction: NO — Employee is unlikely to leave the company.")
        else:
            st.info(f"Predicted Attrition: {prediction}")
