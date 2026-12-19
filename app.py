import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="CareCost | Member Risk Demo", page_icon="🩺", layout="wide")
st.title("🩺 CareCost")
st.caption("Dual-target ML demo · annual claim amount + hospitalisation probability")
st.success("Competition result: 65.0 / 100 public leaderboard score · target: 57.8")
st.caption("The leaderboard score belongs to the final submitted CSV. The interactive demo loads the separately documented saved model artifacts below.")

reg_path = MODEL_DIR / "claim_model.joblib"
cls_path = MODEL_DIR / "hospital_model.joblib"
meta_path = MODEL_DIR / "model_metadata.json"
if not all(p.exists() for p in (reg_path, cls_path, meta_path)):
    st.error("Trained models are missing. Run `python run.py all` from the project folder first.")
    st.stop()

@st.cache_resource
def load_artifacts():
    return (
        joblib.load(reg_path),
        joblib.load(cls_path),
        json.loads(meta_path.read_text(encoding="utf-8")),
    )

claim_model, hospital_model, metadata = load_artifacts()
threshold = float(metadata["hospitalised_threshold"])

with st.sidebar:
    st.subheader("Member profile")
    age = st.slider("Age", 18, 65, 52)
    sex = st.selectbox("Sex", ["F", "M"], index=1)
    bmi_missing = st.checkbox("BMI unavailable", value=False)
    bmi = None if bmi_missing else st.number_input("BMI", min_value=8.0, max_value=60.0, value=33.0, step=0.1)
    children = st.number_input("Children", min_value=0, max_value=4, value=1, step=1)
    smoker = st.selectbox("Smoker", ["no", "yes"], index=1)
    region = st.selectbox("Region", ["North", "South", "East", "West", "Central", "North-East"])
    city_tier = st.selectbox("City tier", [1, 2, 3], index=1)
    occupation = st.selectbox("Occupation", ["Desk", "Field", "Manual"], index=0)
    exercise_days_wk = st.slider("Exercise days per week", 0, 7, 2)
    alcohol = st.selectbox("Alcohol", ["Never", "Occasional", "Regular"], index=0)
    chronic_conditions = st.slider("Chronic conditions", 0, 4, 2)
    policy_type = st.selectbox("Policy type", ["Basic", "Silver", "Gold"], index=1)
    deductible_inr = st.selectbox("Deductible (₹)", [0, 10000, 25000, 50000], index=2)
    prior_claims = st.slider("Prior claims", 0, 5, 1)
    income_lakh = st.number_input("Annual income (₹ lakh)", min_value=0.5, max_value=150.0, value=12.0, step=0.5)
    margin_pct = st.slider("Illustrative premium margin (%)", 0, 50, 15)

member = {
    "age": age, "sex": sex, "bmi": bmi, "children": int(children), "smoker": smoker,
    "region": region, "city_tier": int(city_tier), "occupation": occupation,
    "exercise_days_wk": exercise_days_wk, "alcohol": alcohol,
    "chronic_conditions": chronic_conditions, "policy_type": policy_type,
    "deductible_inr": int(deductible_inr), "prior_claims": prior_claims,
    "income_lakh": income_lakh,
}
X = pd.DataFrame([member], columns=metadata["feature_columns"])
claim = max(0.0, float(claim_model.predict(X)[0]))
probability = float(np.clip(hospital_model.predict_proba(X)[0, 1], 0.0, 1.0))
label = "Higher modelled risk" if probability >= threshold else "Lower modelled risk"
annual_premium = claim * (1 + margin_pct / 100.0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Predicted annual claim", f"₹{claim:,.1f}k")
c2.metric("Hospitalisation probability", f"{probability:.1%}")
c3.metric("Threshold-based flag", label)
c4.metric("Illustrative annual premium", f"₹{annual_premium:,.1f}k")
st.caption(f"Premium formula: predicted claim × (1 + {margin_pct}% markup). Operating threshold: {threshold:.3f} · Regression: {metadata['regression_model']} · Classification: {metadata['classification_model']}")

st.subheader("Smoking scenario")
if smoker == "yes":
    alt = dict(member)
    alt["smoker"] = "no"
    X_alt = pd.DataFrame([alt], columns=metadata["feature_columns"])
    alt_claim = max(0.0, float(claim_model.predict(X_alt)[0]))
    alt_probability = float(np.clip(hospital_model.predict_proba(X_alt)[0, 1], 0.0, 1.0))
    alt_premium = alt_claim * (1 + margin_pct / 100.0)
    d1, d2, d3 = st.columns(3)
    d1.metric("Claim estimate if entered as non-smoker", f"₹{alt_claim:,.1f}k", f"{alt_claim - claim:+,.1f}k vs current")
    d2.metric("Hospitalisation probability in scenario", f"{alt_probability:.1%}", f"{(alt_probability - probability) * 100:+.1f} pp vs current")
    d3.metric("Illustrative annual premium", f"₹{alt_premium:,.1f}k", f"{alt_premium - annual_premium:+,.1f}k vs current")
    st.info("This is a model counterfactual, not a causal estimate or a promise that changing one field will produce this outcome. The premium is only a configurable claim-cost markup, not an actuarially approved price.")
else:
    st.write("Select `yes` for Smoker to compare the model's smoker/non-smoker scenario.")

with st.expander("Model and data notes"):
    st.write(f"Trained on {metadata['training_rows']:,} labelled rows; {len(metadata['feature_columns'])} input features.")
    st.write("BMI missingness is handled by the saved preprocessing pipeline. Inputs are not saved by this demo.")
    st.write(f"Demo artifact models: regression = {metadata['regression_model']}; classification = {metadata['classification_model']}.")
    st.write("Public leaderboard metrics are documented in outputs/model_card.md; they are not presented as local holdout metrics.")
    st.write("The premium is calculated as predicted claim × (1 + the chosen margin). It is a stretch-goal demonstration, not a validated insurance rate.")
    st.write("Prototype only. Do not use the output to price real policies, deny coverage or make clinical decisions.")
