from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Payment Fraud Check", page_icon="🛡️", layout="centered")

ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def load_assets():
    model = joblib.load(ROOT / "models" / "paysim_xgb_model.joblib")
    cols = joblib.load(ROOT / "models" / "paysim_feature_columns.joblib")
    threshold = joblib.load(ROOT / "models" / "paysim_threshold.joblib")
    return model, cols, threshold


model, feature_cols, threshold = load_assets()

st.title("🛡️ Payment Fraud Check")
st.write("Enter the transaction details and we will check if it looks fraudulent.")
st.divider()

with st.form("tx_form"):
    tx_type = st.selectbox("Transaction type", ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"])
    amount = st.number_input("Amount ($)", min_value=0.0, value=1000.0, step=100.0)

    c1, c2 = st.columns(2)
    with c1:
        old_org = st.number_input("Your balance before ($)", min_value=0.0, value=5000.0, step=100.0)
        new_org = st.number_input("Your balance after ($)", min_value=0.0, value=4000.0, step=100.0)
    with c2:
        old_dest = st.number_input("Receiver balance before ($)", min_value=0.0, value=0.0, step=100.0)
        new_dest = st.number_input("Receiver balance after ($)", min_value=0.0, value=0.0, step=100.0)

    submitted = st.form_submit_button("Check Transaction", use_container_width=True)

if submitted:
    row = {c: 0 for c in feature_cols}
    row["step"] = 1
    row["amount"] = amount
    row["oldbalanceOrg"] = old_org
    row["newbalanceOrig"] = new_org
    row["oldbalanceDest"] = old_dest
    row["newbalanceDest"] = new_dest
    row[f"type_{tx_type}"] = 1

    df_input = pd.DataFrame([row])[feature_cols]
    prob = float(model.predict_proba(df_input)[0, 1])

    st.divider()
    st.subheader("Result")
    if prob >= threshold:
        st.error("❌ Likely FRAUD")
    else:
        st.success("✅ Looks legitimate")
    st.metric("Fraud Risk Score", f"{prob * 100:.2f}%")