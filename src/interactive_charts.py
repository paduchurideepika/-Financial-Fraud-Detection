import pandas as pd
import plotly.express as px
import os

# Load cleaned dataset
data = pd.read_csv("data/processed/creditcard_clean.csv")

# Create reports folder
os.makedirs("reports", exist_ok=True)

print("=" * 50)
print("INTERACTIVE FINANCIAL ANALYTICS")
print("=" * 50)

# 1. Fraud vs Genuine Transactions

fraud_counts = data["Class"].value_counts().reset_index()
fraud_counts.columns = ["Transaction Type", "Count"]

fraud_counts["Transaction Type"] = fraud_counts[
    "Transaction Type"
].map({0: "Genuine", 1: "Fraud"})

fig1 = px.bar(
    fraud_counts,
    x="Transaction Type",
    y="Count",
    title="Fraud vs Genuine Transactions",
    text="Count"
)

fig1.write_html("reports/fraud_chart.html")
fig1.show()

# 2. Transaction Amount Distribution

fig2 = px.histogram(
    data,
    x="Amount",
    color="Class",
    nbins=50,
    title="Transaction Amount Distribution"
)

fig2.write_html("reports/amount_chart.html")
fig2.show()

# 3. Fraud Transaction Analysis

fraud_data = data[data["Class"] == 1]

fig3 = px.box(
    data,
    x="Class",
    y="Amount",
    title="Fraud vs Genuine Transaction Amounts"
)

fig3.write_html("reports/fraud_amount_chart.html")
fig3.show()

print("ALL INTERACTIVE CHARTS CREATED SUCCESSFULLY!")
print("Check the reports folder.")