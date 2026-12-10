import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("FINANCIAL FRAUD DETECTION - MACHINE LEARNING")
print("=" * 55)

# 1. Load cleaned dataset
data = pd.read_csv("data/processed/creditcard_clean.csv")

print("\n1. DATASET LOADED")
print("Dataset Shape:", data.shape)

# 2. Separate features and target
X = data.drop("Class", axis=1)
y = data["Class"]

# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n2. TRAINING AND TESTING DATA")
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# 4. Create Machine Learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

# 5. Train model
print("\n3. TRAINING MODEL...")

model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
print("\n4. MODEL PERFORMANCE")

print("Accuracy:",
      accuracy_score(y_test, y_pred))

print("Precision:",
      precision_score(y_test, y_pred, zero_division=0))

print("Recall:",
      recall_score(y_test, y_pred, zero_division=0))

print("F1 Score:",
      f1_score(y_test, y_pred, zero_division=0))

# 8. Classification report
print("\n5. CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 9. Confusion matrix
print("\n6. CONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred))

# 10. Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/fraud_detection_model.pkl"
)

print("\n7. MODEL SAVED SUCCESSFULLY!")

print("=" * 55)