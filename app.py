from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback
from model import predict_infection, get_metadata

app = Flask(__name__)
CORS(app)


@app.route('/predict', methods=['POST'])
def predict():
    """Accept patient/surveillance data and predict the infection type."""
    try:
        data = request.json
        if not data:
            return jsonify({'error': 'No input data provided'}), 400

        result = predict_infection(data)
        return jsonify(result), 200

    except Exception as e:
        print(traceback.format_exc())
        return jsonify({'error': str(e)}), 500


@app.route('/metadata', methods=['GET'])
def model_metadata():
    """Return model metadata (features, classes, accuracy, etc.)."""
    try:
        return jsonify(get_metadata()), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
