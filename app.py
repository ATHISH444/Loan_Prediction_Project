import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load('loan_model.pkl')
st.title("🏦 Loan Approval Prediction")

# Inputs
gender = st.selectbox("Gender",["Male","Female"])

married = st.selectbox("Married",["Yes","No"])

dependents = st.selectbox("Dependents",[0,1,2,3])

education = st.selectbox("Education",
                         ["Graduate","Not Graduate"])

self_employed = st.selectbox("Self Employed",
                             ["Yes","No"])

applicant_income = st.number_input(
    "Applicant Income",
    min_value=0)

coapplicant_income = st.number_input(
    "Coapplicant Income",
    min_value=0)

loan_amount = st.number_input(
    "Loan Amount",
    min_value=0)

loan_term = st.number_input(
    "Loan Amount Term",
    value=360)

credit_history = st.selectbox(
    "Credit History",
    [0,1])

property_area = st.selectbox(
    "Property Area",
    ["Urban","Semiurban","Rural"]
)

if st.button("Predict"):
    
    data = pd.DataFrame({
        'Gender':[gender],
        'Married':[married],
        'Dependents':[dependents],
        'Education':[education],
        'Self_Employed':[self_employed],
        'ApplicantIncome':[applicant_income],
        'CoapplicantIncome':[coapplicant_income],
        'LoanAmount':[loan_amount],
        'Loan_Amount_Term':[loan_term],
        'Credit_History':[credit_history],
        'Property_Area':[property_area]
    })

    prediction = model.predict(data)

    if prediction[0]=='Y':
        st.success("✅ Loan Approved")
    else:
        st.error("❌ Loan Rejected")