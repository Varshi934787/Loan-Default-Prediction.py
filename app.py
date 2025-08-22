import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------------
# Load Trained Model
# -------------------------------
MODEL_PATH = "artifacts/model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found. Please run train_model.py first to train and save the model.")
    st.stop()

model = joblib.load(MODEL_PATH)

st.set_page_config(page_title="Loan Default Prediction", page_icon="💳", layout="centered")
st.title("💳 Loan Default Prediction System")

st.write("Enter borrower details below to predict whether the loan will be **Default** or **Safe**.")

# -------------------------------
# Input Form
# -------------------------------
with st.form("loan_form"):
    income = st.number_input("Applicant Income (₹)", min_value=0, max_value=1000000, value=50000)
    loan_amount = st.number_input("Loan Amount (₹)", min_value=0, max_value=1000000, value=200000)
    loan_term = st.number_input("Loan Term (months)", min_value=1, max_value=360, value=36)
    credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=700)
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    employment_years = st.number_input("Employment Years", min_value=0, max_value=50, value=3)
    existing_loans = st.number_input("Existing Loans", min_value=0, max_value=10, value=1)
    previous_defaults = st.number_input("Previous Defaults", min_value=0, max_value=10, value=0)

    submitted = st.form_submit_button("Predict")

# -------------------------------
# Prediction
# -------------------------------
if submitted:
    # Arrange inputs into DataFrame (must match training columns!)
    features = pd.DataFrame([[income, loan_amount, loan_term, credit_score, age,
                              employment_years, existing_loans, previous_defaults]],
                            columns=["income", "loan_amount", "loan_term", "credit_score",
                                     "age", "employment_years", "existing_loans", "previous_defaults"])

    prediction = model.predict(features)[0]
    prob_default = model.predict_proba(features)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Default ({prob_default:.2%} probability)")
    else:
        st.success(f"✅ Safe to Approve ({(1 - prob_default):.2%} probability)")

    # Show raw probabilities
    st.write("Prediction probabilities:", model.predict_proba(features)[0])
