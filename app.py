from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model khi server khởi động
model = joblib.load('salary_model.pkl')

@app.route('/')
def home():
    return "<h1>Salary Prediction API is Running!</h1>"

@app.route('/predict', methods=['GET'])
def predict():
    # Lấy tham số 'exp' từ URL (VD: ?exp=2.5)
    years_exp = request.args.get('exp', type=float)
    
    if years_exp is None:
        return jsonify({'error': 'Please provide exp parameter'}), 400

    # Dự đoán
    prediction = model.predict([[years_exp]])
    
    return jsonify({
        'years_experience': years_exp,
        'predicted_salary': float(prediction[0]),
        'message': 'Chuc mung ban giau to!'
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)