import streamlit as st
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️", layout="centered")
st.title("❤️ Heart Disease Prediction Dashboard")
st.write("Enter the patient's details below (use numeric values as per dataset encoding):")

# Load trained model
MODEL_PATH = "heart_disease_model.pkl"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Error loading model from {MODEL_PATH}: {e}")
    st.stop()

# Optional model debug info
with st.expander("Model debug info (open to inspect)"):
    st.write("Model type:", type(model))
    if isinstance(model, Pipeline):
        st.write("Pipeline steps:", list(model.named_steps.keys()))
    if hasattr(model, "classes_"):
        st.write("Model classes_:", model.classes_)
    if hasattr(model, "feature_names_in_"):
        st.write("feature_names_in_:", list(model.feature_names_in_))
    st.write("Supports predict_proba:", hasattr(model, "predict_proba"))

st.markdown("---")

# Input fields (numeric encoded)
st.subheader("🧮 Input Features (Use encoded numeric values)")

age = st.number_input("Age", min_value=1, max_value=120, value=30)
sex = st.selectbox("Sex (0 = Female, 1 = Male)", [0, 1])
chest_pain = st.selectbox("Chest Pain Type (3 = TA, 1 = ATA, 2 = NAP, 0 = ASY)", [0, 1, 2, 3])
resting_bp = st.number_input("Resting BP (mm Hg)", min_value=0, max_value=300, value=120)
cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=0, max_value=1000, value=200)
fasting_bs = st.selectbox("Fasting BS > 120 mg/dl (0 = No, 1 = Yes)", [0, 1])
rest_ecg = st.selectbox("Resting ECG (2 = Normal, 1 = ST, 0 = LVH)", [0, 1, 2])
max_hr = st.number_input("Max HR", min_value=20, max_value=300, value=150)
exercise_angina = st.selectbox("Exercise Angina (0 = No, 1 = Yes)", [0, 1])
oldpeak = st.number_input("Oldpeak", min_value=0.0, max_value=20.0, value=1.0, step=0.1)
st_slope = st.selectbox("ST Slope (2 = Up, 1 = Flat, 0 = Down)", [0, 1, 2])

# Prepare input array
features = np.array([[age, sex, chest_pain, resting_bp, cholesterol,
                      fasting_bs, rest_ecg, max_hr, exercise_angina,
                      oldpeak, st_slope]])

# Prediction
if st.button("🔍 Predict"):
    try:
        prediction = model.predict(features)
        pred = int(np.asarray(prediction).ravel()[0])
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.stop()

    proba_str = None
    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(features)[0]
            if len(proba) == 2:
                positive_class_index = 1
                prob_pos = float(proba[positive_class_index])
                proba_str = f"{prob_pos*100:.1f}% probability of Heart Disease"
            else:
                proba_str = ", ".join(
                    [f"class {c}: {p:.3f}" for c, p in zip(getattr(model, "classes_", range(len(proba))), proba)]
                )
    except Exception as e:
        proba_str = f"(predict_proba failed: {e})"

    st.write("Model raw prediction output:", prediction.tolist())
    if proba_str:
        st.write("Model probabilities:", proba_str)

    if pred == 1:
        st.error("🚨 High risk of Heart Disease!")
    else:
        st.success("✅ Low risk. Heart looks healthy!")

st.caption("Developed by Sneha 💻")


