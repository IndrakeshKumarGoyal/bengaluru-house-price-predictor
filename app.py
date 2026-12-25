from pathlib import Path
import urllib.request
import joblib
import pandas as pd
import json
import streamlit as st

st.set_page_config(
    page_title="Bengaluru House Price Predictor", page_icon="🏠"
)

MODEL_PATH = Path("house_model.pkl")
MODEL_URL = (
    "https://github.com/IndrakeshKumarGoyal/"
    "bengaluru-house-price-predictor/releases/download/v1.0/house_model.pkl"
)

@st.cache_resource

def load_model():
    if not MODEL_PATH.exists():
        with st.spinner("Downloading model from v1.0 release..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    return joblib.load(MODEL_PATH)

model = load_model()


st.title("🏠 Bengaluru House Price Predictor")
st.caption(
    "Baseline Random Forest model (R²: 0.628, MAE: 29.21 Lakhs on test split)"
)
with open("locations.json", "r") as f:
  locations = json.load(f)

location = st.selectbox("Location", locations)
total_sqft = st.number_input(
    "Total Area (sq ft)", min_value=300.0, max_value=15000.0, value=1200.0
)
bhk = st.selectbox("BHK", [1, 2, 3, 4, 5, 6])
bath = st.selectbox("Bathrooms", [1, 2, 3, 4, 5, 6])

if st.button("Predict Price"):
  input_df = pd.DataFrame([{
      "location": location,
      "total_sqft": float(total_sqft),
      "bath": float(bath),
      "bhk": int(bhk),
  }])
  pred = model.predict(input_df)[0]
  st.success(f"Estimated Price: ₹ {pred:.2f} Lakhs")