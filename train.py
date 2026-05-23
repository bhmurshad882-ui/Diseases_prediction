import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import json
import os

def main():
    print("=" * 65)
    print("  Pakistan Infectious Disease - ML Training Pipeline")
    print("=" * 65)

    # -- 1. Load Data ------------------------------------------
    print("\n[1/5] Loading dataset...")
    csv_path = os.path.join(os.path.dirname(__file__), '..', 'pakistan_infectious_disease_surveillance_2018_2026.csv')
    df = pd.read_csv(csv_path)
    print(f"      Loaded {df.shape[0]} samples with {df.shape[1]} columns")

    # -- 2. Feature Engineering --------------------------------
    print("\n[2/5] Feature engineering...")

    # Target
    target_col = 'disease'
    y = df[target_col]

    # Select meaningful features for prediction
    numeric_features = [
        'reporting_delay_days', 'month',
        'latitude', 'longitude',
        'suspected_cases', 'confirmed_cases', 'deaths',
        'hospitalizations', 'recovery_count',
        'avg_temperature', 'rainfall_mm', 'humidity',
        'population', 'population_density',
        'sanitation_index', 'vaccination_rate',
        'hospitals', 'doctors', 'hospital_beds',
        'severity_index'
    ]

    categorical_features = ['province', 'case_classification']

    X = df[numeric_features + categorical_features]

    print(f"      Numeric features:     {len(numeric_features)}")
    print(f"      Categorical features: {len(categorical_features)}")
    print(f"      Target classes:       {y.nunique()} -> {y.unique().tolist()}")

    # -- 3. Preprocessing -------------------------------------
    print("\n[3/5] Preprocessing & splitting...")

    # Encode target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    class_names = label_encoder.classes_.tolist()

    # Build preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
        ]
    )

    X_processed = preprocessor.fit_transform(X)

    # Get all feature names after transformation
    cat_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features).tolist()
    all_feature_names = numeric_features + cat_feature_names

    print(f"      Total processed features: {X_processed.shape[1]}")

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"      Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # -- 4. Train ANN -----------------------------------------
    print("\n[4/5] Training ANN (MLPClassifier)...")
    model = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        max_iter=300,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        batch_size=256,
        verbose=True
    )
    model.fit(X_train, y_train)

    # -- 5. Evaluate ------------------------------------------
    print("\n[5/5] Evaluating...")
    y_pred = model.predict(X_test)
    train_acc = model.score(X_train, y_train)
    test_acc = accuracy_score(y_test, y_pred)

    print(f"\n      Train Accuracy: {train_acc:.4f}")
    print(f"      Test  Accuracy: {test_acc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=class_names)}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")

    # -- Save Artifacts ----------------------------------------
    print("\nSaving artifacts...")
    model_dir = os.path.dirname(__file__)

    joblib.dump(model, os.path.join(model_dir, 'infection_model.pkl'))
    joblib.dump(preprocessor, os.path.join(model_dir, 'preprocessor.pkl'))
    joblib.dump(label_encoder, os.path.join(model_dir, 'label_encoder.pkl'))

    # Province and district info for the frontend dropdowns
    provinces = sorted(df['province'].unique().tolist())
    districts_by_province = {}
    for prov in provinces:
        districts_by_province[prov] = sorted(df[df['province'] == prov]['district'].unique().tolist())

    # Metadata for frontend
    metadata = {
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "all_feature_names": all_feature_names,
        "class_names": class_names,
        "provinces": provinces,
        "districts_by_province": districts_by_province,
        "case_classifications": sorted(df['case_classification'].unique().tolist()),
        "train_accuracy": round(train_acc * 100, 2),
        "test_accuracy": round(test_acc * 100, 2),
        "num_samples": int(df.shape[0]),
        "architecture": "256 -> 128 -> 64 (ReLU, Adam)",
        "confusion_matrix": cm.tolist()
    }

    with open(os.path.join(model_dir, 'model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print("      [OK] infection_model.pkl")
    print("      [OK] preprocessor.pkl")
    print("      [OK] label_encoder.pkl")
    print("      [OK] model_metadata.json")
    print("\n" + "=" * 65)
    print(f"  Training Complete - Test Accuracy: {test_acc*100:.2f}%")
    print("=" * 65)

if __name__ == '__main__':
    main()
