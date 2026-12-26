import json
from flask import Flask, request, jsonify, render_template
import pandas as pd
import pickle

app = Flask(__name__)

# Apne existing model loading logic ke hisaab se path/loader adjust karein
with open("house_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    input_df = pd.DataFrame([{
        "location": data["location"],
        "total_sqft": float(data["total_sqft"]),
        "bath": float(data["bath"]),
        "bhk": int(data["bhk"]),
    }])
    pred = model.predict(input_df)[0]
    return jsonify({"predicted_price": round(float(pred), 2)})

@app.route("/locations")
def locations():
    with open("locations.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    locs = data["locations"] if isinstance(data, dict) else data
    return jsonify({"locations": locs})

if __name__ == "__main__":
    app.run(debug=True)



