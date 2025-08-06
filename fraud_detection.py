import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Load model
model = joblib.load("fraud_detection_model.pkl")
scale = joblib.load('robust_scaler.pkl')
print("✅ Successfully loaded pkl file")

# App title
st.set_page_config(page_title="Transaction Fraud Detection App", layout="centered")
st.title("🚨 Fraud Transaction Prediction")
st.markdown("Enter transaction details below. The model will predict if the transaction is **fraudulent**.")
st.divider()

# ---- input fields ----

# numeric inputs
accountAgeDays = st.number_input("Account Age (days)", min_value=0, value=100)
numItems = st.number_input("Number of Items", min_value=1, value=1)
localTime = st.number_input("Transaction Time (0–24)", min_value=0.0, max_value=24.0, value=14.0)
paymentMethodAgeDays = st.number_input("Payment Method Age (days)", min_value=0.0, value=30.0)

# Binary field
isWeekend = st.selectbox("Did this occur on a weekend?", [0, 1])

# Derived features
accountToPaymentGap = accountAgeDays - paymentMethodAgeDays
isNewPaymentMethod = 1 if paymentMethodAgeDays < 10 else 0

# Categorical one-hot encoding
paymentMethod = ['creditcard' , 'paypal' , 'storecredit'] 
selected_method = st.selectbox("Payment Method", paymentMethod)
paymentMethod_encoded = {f'paymentMethod_{method}': 1 if method == selected_method else 0 for method in paymentMethod}

Category = ['electronics' , 'food' , 'shopping']
selected_category = st.selectbox("Transaction Type", Category)
category_encoded = {f'Category_{cat}': 1 if cat == selected_category else 0 for cat in Category}

print("✅ Successfully loaded inputs")

# ---- Combine all inputs ----
input_data = {
    'accountAgeDays': accountAgeDays,
    'numItems': numItems,
    'localTime': localTime,
    'paymentMethodAgeDays': paymentMethodAgeDays,
    'isWeekend': isWeekend,
    'accountToPaymentGap': accountToPaymentGap,
    'isNewPaymentMethod': isNewPaymentMethod
    
}

# Add encoded categorical fields
input_data.update(paymentMethod_encoded)
input_data.update(category_encoded)

# ---- Prepare DataFrame for model ----
# Final list of features
features = list(input_data.keys())
input_df = pd.DataFrame([input_data], columns=features)

# ---- Scale data ----
input_scaled = scale.transform(input_df)

print("✅ Successfully prepared & scaled model dataframe")

# ---- Predict ----
if st.button("🔍 Predict Fraud"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    st.subheader("🔎 Prediction Result:")
    if prediction == 1:
        st.error(f"⚠️ Fraudulent Transaction Detected!\n\n**Fraud Probability:** {probability:.2%}")
    else:
        st.success(f"✅ Legitimate Transaction\n\n**Fraud Probability:** {probability:.2%}")

    st.progress(int(probability * 100))

    print("✅ Successfully made prediction")