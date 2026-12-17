from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Transaction Fraud Check", page_icon="🛡️", layout="centered")

ROOT = Path(__file__).resolve().parent.parent
THRESHOLD = 0.5  # lower (e.g. 0.3) to flag more transactions


@st.cache_resource
def load_assets():
    model = joblib.load(ROOT / "models" / "xgb_fraud_model.joblib")
    cols = joblib.load(ROOT / "models" / "feature_columns.joblib")
    return model, cols


@st.cache_data
def load_samples():
    df = pd.read_csv(ROOT / "data" / "creditcard.csv")
    return (
        df[df["Class"] == 1].reset_index(drop=True),
        df[df["Class"] == 0].reset_index(drop=True),
    )


model, feature_cols = load_assets()
fraud_df, normal_df = load_samples()
v_cols = [c for c in feature_cols if c.startswith("V")]

# Session defaults
for c in feature_cols:
    st.session_state.setdefault(c, 0.0)

# ---------- Header ----------
st.title("🛡️ Transaction Fraud Check")
st.write("Enter the transaction details and the model will tell you if it looks fraudulent.")

# ---------- Quick demo ----------
st.caption("Don't have real values? Load a sample transaction:")
b1, b2 = st.columns(2)


def load_sample(pool):
    row = pool.sample(1).iloc[0]
    for c in feature_cols:
        st.session_state[c] = float(row[c])


b1.button("Load normal sample", on_click=load_sample, args=(normal_df,), use_container_width=True)
b2.button("Load fraud sample", on_click=load_sample, args=(fraud_df,), use_container_width=True)

st.divider()

# ---------- Main inputs ----------
st.subheader("Transaction Details")
c1, c2 = st.columns(2)
c1.number_input("Amount ($)", min_value=0.0, step=10.0, key="Amount")
c2.number_input("Time (seconds since first transaction)", min_value=0.0, step=60.0, key="Time")

# ---------- Advanced: V1-V28 ----------
with st.expander("Advanced bank signals (V1-V28)"):
    pasted = st.text_area(
        "Paste V1-V28 values (comma separated, 28 numbers)",
        placeholder="-1.35, -0.07, 2.53, ...",
    )
    if st.button("Apply pasted values"):
        try:
            vals = [float(x) for x in pasted.replace("\n", ",").split(",") if x.strip()]
            assert len(vals) == len(v_cols)
            for c, v in zip(v_cols, vals):
                st.session_state[c] = v
            st.success("Values applied.")
        except Exception:
            st.error(f"Please paste exactly {len(v_cols)} numbers.")

    cols = st.columns(4)
    for i, c in enumerate(v_cols):
        cols[i % 4].number_input(c, format="%.4f", key=c)

# ---------- Predict ----------
if st.button("Check Fraud Risk", type="primary", use_container_width=True):
    df_input = pd.DataFrame([{c: st.session_state[c] for c in feature_cols}])[feature_cols]
    prob = float(model.predict_proba(df_input)[0, 1])

    st.divider()
    st.subheader("Result")
    if prob >= THRESHOLD:
        st.error("❌ Likely FRAUD")
    else:
        st.success("✅ Looks legitimate")
    st.metric("Fraud Risk Score", f"{prob * 100:.2f}%")