"""
Train a RandomForestClassifier to predict weather condition from meteorological readings.
Saves model, label encoder, and feature list to ml/model/.

Usage:
    python train_model.py
"""

import json
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_data.csv")
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "weather_condition_model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_names.json")

FEATURES = [
    "temp_c",
    "feelslike_c",
    "humidity",
    "wind_kph",
    "wind_degree",
    "pressure_mb",
    "precip_mm",
    "cloud",
    "uv",
    "visibility_km",
    "dewpoint_c",
    "windchill_c",
    "heatindex_c",
    "gust_kph",
    "is_day",
]


def main():
    if not os.path.exists(DATA_CSV):
        raise FileNotFoundError(
            f"Training data not found at {DATA_CSV}. "
            "Run prepare_training_data.py first."
        )

    print(f"Loading training data from {DATA_CSV}...")
    df = pd.read_csv(DATA_CSV)
    print(f"Dataset: {len(df):,} rows")

    available_features = [f for f in FEATURES if f in df.columns]
    df = df[available_features + ["condition_text"]].copy()

    # Fill derived fields that may be partially null
    for col in ["windchill_c", "heatindex_c", "dewpoint_c"]:
        if col in df.columns:
            df[col] = df[col].fillna(df["temp_c"])

    df = df.dropna()
    print(f"After cleaning: {len(df):,} rows")
    print(f"Features ({len(available_features)}): {available_features}")
    print(f"Unique conditions: {df['condition_text'].nunique()}")

    X = df[available_features]
    y = df["condition_text"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"\nClasses ({len(le.classes_)}): {list(le.classes_)}")

    # Require at least 2 samples per class for stratified split
    class_counts = pd.Series(y_encoded).value_counts()
    rare_classes = class_counts[class_counts < 2].index
    if len(rare_classes) > 0:
        before_rare = len(X)
        mask = ~pd.Series(y_encoded).isin(rare_classes)
        X = X[mask.values]
        y_encoded = y_encoded[mask.values]
        print(f"Removed {before_rare - len(X)} rows with rare classes")

    if len(X) < 5 or len(set(y_encoded)) < 2 or int(len(X) * 0.2) < len(set(y_encoded)):
        print(f"Not enough samples/classes to train yet (rows={len(X)}, classes={len(set(y_encoded))}). Skipping.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"\nTrain: {len(X_train):,}  |  Test: {len(X_test):,}")

    print("Training RandomForestClassifier...")
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nTest Accuracy: {acc:.4f}  ({acc * 100:.1f}%)")
    print("\nClassification Report:")
    present_labels = sorted(set(y_test) | set(y_pred))
    classif_report = classification_report(y_test, y_pred, labels=present_labels, target_names=le.classes_[present_labels])
    print(classif_report)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(le, ENCODER_PATH)
    with open(FEATURES_PATH, "w") as f:
        json.dump(available_features, f)

    # Save classification report and simple metrics for dashboard consumption
    report_path = os.path.join(MODEL_DIR, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(classif_report)

    metrics = {
        "accuracy": float(acc),
        "n_classes": int(len(le.classes_)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "trained_at": pd.Timestamp.now().isoformat(),
    }
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f)

    print(f"\nModel   → {MODEL_PATH}")
    print(f"Encoder → {ENCODER_PATH}")
    print(f"Features→ {FEATURES_PATH}")
    print("\nDone. You can now start the Streamlit dashboard to use predictions.")


if __name__ == "__main__":
    main()
