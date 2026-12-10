# Financial Fraud Detection Project
# Step 17 - Loading Financial Dataset

import pandas as pd

# Load dataset
data = pd.read_csv("data/creditcard.csv")

# Display project title
print("=" * 60)
print("FINANCIAL FRAUD DETECTION - DATA ANALYSIS")
print("=" * 60)

# Display dataset shape
print("\n1. DATASET INFORMATION")
print("Total Rows:", data.shape[0])
print("Total Columns:", data.shape[1])

# Display first five records
print("\n2. FIRST FIVE TRANSACTIONS")
print(data.head())

# Display column names
print("\n3. COLUMN NAMES")
print(data.columns.tolist())

# Display dataset information
print("\n4. DATASET DETAILS")
data.info()

# Check missing values
print("\n5. MISSING VALUES")
print(data.isnull().sum().sum())

# Check duplicate records
print("\n6. DUPLICATE RECORDS")
print(data.duplicated().sum())

# Count fraud and genuine transactions
print("\n7. TRANSACTION CLASSIFICATION")
print(data["Class"].value_counts())

# Calculate fraud percentage

print("\n8. FRAUD ANALYSIS")

total_transactions = len(data)

fraud_transactions = data[data["Class"] == 1].shape[0]

genuine_transactions = data[data["Class"] == 0].shape[0]

fraud_percentage = (fraud_transactions / total_transactions) * 100

genuine_percentage = (genuine_transactions / total_transactions) * 100

print("Total Transactions:", total_transactions)

print("Fraud Transactions:", fraud_transactions)

print("Genuine Transactions:", genuine_transactions)

print("Fraud Percentage:", round(fraud_percentage, 4), "%")

print("Genuine Percentage:", round(genuine_percentage, 4), "%")

# 9. TRANSACTION AMOUNT ANALYSIS

print("\n9. TRANSACTION AMOUNT ANALYSIS")

print("Average Transaction Amount:",
      round(data["Amount"].mean(), 2))

print("Maximum Transaction Amount:",
      round(data["Amount"].max(), 2))

print("Minimum Transaction Amount:",
      round(data["Amount"].min(), 2))

print("Total Transaction Amount:",
      round(data["Amount"].sum(), 2))

# Compare genuine and fraudulent amounts

print("\n10. FRAUD VS GENUINE AMOUNT ANALYSIS")

print("\nGenuine Transactions:")
print(data[data["Class"] == 0]["Amount"].describe())

print("\nFraudulent Transactions:")
print(data[data["Class"] == 1]["Amount"].describe())

print("\nDATASET LOADED SUCCESSFULLY!")