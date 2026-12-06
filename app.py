from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load the exported Logistic Regression model pipeline
model = joblib.load('logistic_regression_model.joblib')

@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Flask API for Diabetes Prediction is running! Use the /predict endpoint with a POST request."})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the input JSON data
        data = request.get_json(force=True)
        
        # Convert inputs into a Pandas DataFrame to match pipeline structure
        # Expected keys: ['gender', 'age', 'hypertension', 'heart_disease', 'smoking_history', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        input_df = pd.DataFrame([data])
        
        # Make prediction and obtain probabilities
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0][1]
        
        # Return prediction results
        return jsonify({
            'diabetes_prediction': int(prediction),
            'probability_of_diabetes': float(probability)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Run Flask on port 5000
    app.run(host='0.0.0.0', port=5000)
