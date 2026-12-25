import json
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bengaluru House Price Predictor", page_icon="🏠"
)
st.title("🏠 Bengaluru House Price Predictor")
st.caption(
    "Baseline Random Forest model (R²: 0.628, MAE: 29.21 Lakhs on test split)"
)

with open("house_model.pkl", "rb") as f:
  model = pickle.load(f)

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