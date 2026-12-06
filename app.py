
from flask import Flask, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Get the directory where app.py exists
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained ML model
MODEL_PATH = os.path.join(
    BASE_DIR,
    'logistic_regression_model.joblib'
)

model = joblib.load(MODEL_PATH)


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Flask API for Diabetes Prediction is running!"
    })


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "Invalid JSON input"}), 400

        expected_columns = [
            'gender',
            'age',
            'hypertension',
            'heart_disease',
            'smoking_history',
            'bmi',
            'HbA1c_level',
            'blood_glucose_level'
        ]

        missing = [
            col for col in expected_columns
            if col not in data
        ]

        if missing:
            return jsonify({
                "error": "Missing input fields",
                "missing_fields": missing
            }), 400

        input_df = pd.DataFrame(
            [{col: data[col] for col in expected_columns}]
        )

        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]

        return jsonify({
            "diabetes_prediction": int(prediction),
            "probability_of_diabetes": float(probability)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
