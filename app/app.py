from flask import Flask, render_template, request
import pickle
import pandas as pd
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static")
)

# Load model
model_path = os.path.join(BASE_DIR, "..", "models", "model.pkl")

with open(model_path, "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = {
            "bedrooms": [float(request.form["bedrooms"])],
            "bathrooms": [float(request.form["bathrooms"])],
            "sqft_living": [float(request.form["sqft_living"])],
            "sqft_lot": [5000],
            "floors": [1],
            "waterfront": [0],
            "view": [0],
            "condition": [3],
            "sqft_above": [1500],
            "sqft_basement": [0],
            "yr_built": [2000],
            "yr_renovated": [0],
            "city": ["Seattle"],
            "statezip": ["WA 98178"]
        }

        df = pd.DataFrame(data)

        prediction = model.predict(df)[0]

        prediction_text = f"Predicted Price: ${prediction:,.2f}"

        return render_template(
            "index.html",
            prediction_text=prediction_text
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )

if __name__ == "__main__":
    app.run(debug=True)