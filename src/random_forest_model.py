import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("=" * 55)
print("RANDOM FOREST - FRAUD DETECTION")
print("=" * 55)

# 1. Load cleaned dataset
data = pd.read_csv("data/processed/creditcard_clean.csv")

X = data.drop("Class", axis=1)
y = data["Class"]

print("\n1. DATASET LOADED")
print("Dataset Shape:", data.shape)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n2. TRAINING DATA:", len(X_train))
print("TESTING DATA:", len(X_test))

# 3. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# 4. Train model
print("\n3. TRAINING RANDOM FOREST MODEL...")
model.fit(X_train, y_train)

print("MODEL TRAINED SUCCESSFULLY!")

# 5. Predictions
y_pred = model.predict(X_test)

# 6. Evaluation
print("\n4. MODEL PERFORMANCE")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

# 7. Classification report
print("\n5. CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 8. Confusion matrix
print("\n6. CONFUSION MATRIX")

print(confusion_matrix(y_test, y_pred))

# 9. Save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\n7. RANDOM FOREST MODEL SAVED SUCCESSFULLY!")

print("=" * 55)