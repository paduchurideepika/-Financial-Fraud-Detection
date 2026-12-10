import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Load cleaned dataset
data = pd.read_csv("data/processed/creditcard_clean.csv")

# Create output folder
os.makedirs("reports", exist_ok=True)

# Set visualization style
sns.set_style("whitegrid")

# 1. Fraud vs Genuine Transactions

plt.figure(figsize=(8, 5))

sns.countplot(
    data=data,
    x="Class"
)

plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.savefig("reports/fraud_distribution.png")
plt.show()


# 2. Transaction Amount Distribution

plt.figure(figsize=(8, 5))

sns.histplot(
    data=data,
    x="Amount",
    bins=50
)

plt.title("Transaction Amount Distribution")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.savefig("reports/amount_distribution.png")
plt.show()


# 3. Fraud vs Genuine Amount Comparison

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=data,
    x="Class",
    y="Amount"
)

plt.title("Fraud vs Genuine Transaction Amounts")
plt.xlabel("Transaction Class (0 = Genuine, 1 = Fraud)")
plt.ylabel("Amount")

plt.savefig("reports/fraud_amount_comparison.png")
plt.show()

print("ALL VISUALIZATIONS CREATED SUCCESSFULLY!")
print("Check the reports folder for your charts.")