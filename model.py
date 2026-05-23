import joblib
import os
import json
import numpy as np
import pandas as pd

# ── Load artifacts at module level (once) ─────────────────────
MODEL_DIR = os.path.dirname(__file__)

model = joblib.load(os.path.join(MODEL_DIR, 'infection_model.pkl'))
preprocessor = joblib.load(os.path.join(MODEL_DIR, 'preprocessor.pkl'))
label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))

with open(os.path.join(MODEL_DIR, 'model_metadata.json'), 'r') as f:
    metadata = json.load(f)

NUMERIC_FEATURES = metadata['numeric_features']
CATEGORICAL_FEATURES = metadata['categorical_features']
CLASS_NAMES = metadata['class_names']


def get_metadata():
    """Return model metadata for the frontend."""
    return metadata


def predict_infection(features: dict):
    """
    Predict infectious disease from a dictionary of features.
    Returns prediction, confidence, and all class probabilities.
    """
    # Build DataFrame with correct columns
    row = {}
    for f in NUMERIC_FEATURES:
        row[f] = float(features.get(f, 0.0))
    for f in CATEGORICAL_FEATURES:
        row[f] = str(features.get(f, ''))

    df = pd.DataFrame([row])

    # Preprocess (scaling + one-hot encoding)
    X_processed = preprocessor.transform(df)

    # Predict
    probs = model.predict_proba(X_processed)[0]
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    disease_name = label_encoder.inverse_transform([pred_idx])[0]

    # Per-class probabilities
    class_probs = {cls: round(float(p) * 100, 2) for cls, p in zip(CLASS_NAMES, probs)}

    return {
        "prediction": str(disease_name),
        "confidence": round(confidence * 100, 2),
        "class_probabilities": class_probs
    }
