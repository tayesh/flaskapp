from flask import Flask, request, jsonify
import tensorflow as tf
import numpy as np

app = Flask(__name__)
model = tf.keras.models.load_model('my_model.keras')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_val = data.get('input')
    if input_val is None:
        return jsonify({"error": "No input provided"}), 400
    input_array = np.array([[float(input_val)]])
    prediction = model.predict(input_array)
    return jsonify({"prediction": float(prediction[0][0])})

if __name__ == '__main__':
    app.run()
