
from pathlib import Path

import cv2
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from utils.feature_extraction import extract_features


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "plant_model.joblib"

CLASSES = {
    "Tomato___healthy": "Healthy",
    "Tomato___Early_blight": "Early Blight",
    "Tomato___Late_blight": "Late Blight",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot"
}

X = []
y = []

for folder_name, label in CLASSES.items():

    folder_path = DATASET_PATH / folder_name

    if not folder_path.exists():
        raise FileNotFoundError(
            f"Missing folder: {folder_path}"
        )

    print(f"Processing: {label}")

    count = 0

    for image_path in sorted(folder_path.iterdir()):

        if image_path.suffix.lower() not in (
            ".jpg", ".jpeg", ".png"
        ):
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        try:
            features = extract_features(image)

            X.append(features)
            y.append(label)

            count += 1

        except ValueError:
            print(f"Skipped: {image_path.name}")

    print(f"Loaded {count} images")

    if count < 5:
        raise ValueError(
            f"Not enough images for {label}"
        )

X = np.array(X)
y = np.array(y)

print("Total images:", len(X))
print("Total features:", X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("Training model...")

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print("Class order:", model.classes_)
print(confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
))

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print(MODEL_PATH)
