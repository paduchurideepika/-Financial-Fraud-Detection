import joblib
import pandas as pd

# Load trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

print("=" * 50)
print("FINANCIAL FRAUD PREDICTION SYSTEM")
print("=" * 50)

# Load one transaction from the dataset for demonstration
data = pd.read_csv("data/processed/creditcard_clean.csv")

# Select a transaction
transaction = data.drop("Class", axis=1).iloc[[0]]

# Predict transaction
prediction = model.predict(transaction)[0]

probability = model.predict_proba(transaction)[0][1]

print("\nTRANSACTION DETAILS")
print(transaction[["Time", "Amount"]])

print("\nPREDICTION RESULT")

if prediction == 1:
    print("WARNING: POTENTIAL FRAUD DETECTED!")
else:
    print("TRANSACTION CLASSIFIED AS GENUINE.")

print("Fraud Probability:", round(probability * 100, 2), "%")

print("\nPREDICTION COMPLETED SUCCESSFULLY!")
print("=" * 50)