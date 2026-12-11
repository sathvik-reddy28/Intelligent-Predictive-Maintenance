from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

model = joblib.load(Path(__file__).parent / "model.joblib")

st.title("Machine Failure Prediction")

machine_type = st.selectbox("Product type", ["L", "M", "H"])
air = st.number_input("Air temperature [K]", 290.0, 310.0, 300.0)
process = st.number_input("Process temperature [K]", 300.0, 320.0, 310.0)
speed = st.number_input("Rotational speed [rpm]", 1100, 2900, 1500)
torque = st.number_input("Torque [Nm]", 0.0, 80.0, 40.0)
wear = st.number_input("Tool wear [min]", 0, 260, 100)

if st.button("Predict"):
    row = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air,
        "Process temperature [K]": process,
        "Rotational speed [rpm]": speed,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    risk = float(model.predict_proba(row)[0, 1])
    st.metric("Model failure score", f"{risk:.1%}")
    if risk >= 0.20:
        st.error("Likely failure: inspect the machine")
    else:
        st.success("No failure predicted")
