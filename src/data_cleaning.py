import pandas as pd
import os

# Load original dataset
data = pd.read_csv("data/creditcard.csv")

print("=" * 50)
print("FINANCIAL DATA CLEANING")
print("=" * 50)

# 1. Original dataset information
print("\n1. ORIGINAL DATASET")
print("Total Rows:", data.shape[0])
print("Total Columns:", data.shape[1])

# 2. Check missing values
print("\n2. MISSING VALUES")
print("Total Missing Values:", data.isnull().sum().sum())

# 3. Check duplicate records
print("\n3. DUPLICATE RECORDS")
duplicates = data.duplicated().sum()
print("Duplicate Records:", duplicates)

# 4. Remove duplicate records
cleaned_data = data.drop_duplicates().copy()

print("\n4. AFTER REMOVING DUPLICATES")
print("Original Rows:", data.shape[0])
print("Cleaned Rows:", cleaned_data.shape[0])
print("Removed Rows:", data.shape[0] - cleaned_data.shape[0])

# 5. Check fraud distribution after cleaning
print("\n5. FRAUD DISTRIBUTION")
print(cleaned_data["Class"].value_counts())

# 6. Save cleaned dataset
os.makedirs("data/processed", exist_ok=True)

cleaned_data.to_csv(
    "data/processed/creditcard_clean.csv",
    index=False
)

print("\n6. CLEANED DATASET SAVED SUCCESSFULLY!")
print("=" * 50)