import streamlit as st
import pandas as pd
import joblib
import os

# -------------------------
# Load files safely
# -------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(os.path.join(BASE_DIR, "best_rf_model.pkl"))
features = joblib.load(os.path.join(BASE_DIR, "features.pkl"))

st.set_page_config(page_title="Customer Churn Prediction", layout="centered")

st.title("📉 Customer Churn Prediction App")
st.write("Predict whether a customer is likely to churn.")

# -------------------------
# User Input Section
# -------------------------
gender = st.selectbox("Gender", ["Male", "Female"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["Yes", "No"])
tenure = st.number_input("Tenure (months)", min_value=0)
phone = st.selectbox("Phone Service", ["Yes", "No"])
multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
payment = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthly = st.number_input("Monthly Charges", min_value=0.0)
total = st.number_input("Total Charges", min_value=0.0)

# -------------------------
# Create Input DataFrame
# -------------------------
input_df = pd.DataFrame({
    'gender': [gender],
    'SeniorCitizen': [senior],
    'Partner': [partner],
    'Dependents': [dependents],
    'tenure': [tenure],
    'PhoneService': [phone],
    'MultipleLines': [multiple],
    'InternetService': [internet],
    'OnlineSecurity': [security],
    'OnlineBackup': [backup],
    'DeviceProtection': [device],
    'TechSupport': [support],
    'StreamingTV': [tv],
    'StreamingMovies': [movies],
    'Contract': [contract],
    'PaperlessBilling': [paperless],
    'PaymentMethod': [payment],
    'MonthlyCharges': [monthly],
    'TotalCharges': [total]
})

# -------------------------
# One-Hot Encode & Align Features
# -------------------------
encoded_df = pd.get_dummies(input_df)
encoded_df = encoded_df.reindex(columns=features, fill_value=0)

# -------------------------
# Prediction
# -------------------------
if st.button("Predict Churn"):
    prediction = model.predict(encoded_df)[0]
    probability = model.predict_proba(encoded_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ Customer is likely to CHURN (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Customer is NOT likely to churn (Probability: {probability:.2f})")
