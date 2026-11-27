
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.title("Hotel Booking Cancellation Prediction")

st.success("Streamlit is working!")

try:
    model_path = Path(__file__).parent / "hotel_model.joblib"

    model = joblib.load(model_path)

    st.success("Random Forest model loaded successfully!")

    st.subheader("Model Features")
    st.write(list(model.feature_names_in_))

except Exception as e:
    st.error("Model loading failed")
    st.exception(e)
