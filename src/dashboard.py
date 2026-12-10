import streamlit as st
import pandas as pd
import plotly.express as px
import os

# Page configuration
st.set_page_config(
    page_title="Financial Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Title
st.title("💳 Financial Data Analytics & Fraud Detection")
st.markdown("### Interactive Financial Transaction Monitoring Dashboard")

# Load dataset
DATA_PATH = "data/processed/creditcard_clean.csv"

if not os.path.exists(DATA_PATH):
    st.error("Dataset not found. Check the dataset path.")
    st.stop()

data = pd.read_csv(DATA_PATH)

# Calculate statistics
total_transactions = len(data)
fraud_transactions = int(data["Class"].sum())
genuine_transactions = total_transactions - fraud_transactions
fraud_percentage = (fraud_transactions / total_transactions) * 100

# Dashboard metrics
st.markdown("---")
st.subheader("📊 Transaction Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Transactions", f"{total_transactions:,}")
col2.metric("Genuine Transactions", f"{genuine_transactions:,}")
col3.metric("Fraud Transactions", f"{fraud_transactions:,}")
col4.metric("Fraud Percentage", f"{fraud_percentage:.4f}%")

st.markdown("---")

# Transaction distribution
st.subheader("📈 Transaction Distribution")

class_data = pd.DataFrame({
    "Transaction Type": ["Genuine", "Fraud"],
    "Count": [genuine_transactions, fraud_transactions]
})

col1, col2 = st.columns(2)

with col1:
    fig = px.pie(
        class_data,
        names="Transaction Type",
        values="Count",
        title="Genuine vs Fraud Transactions",
        hole=0.4
    )
    st.plotly_chart(fig, width="stretch")

with col2:
    fig = px.bar(
        class_data,
        x="Transaction Type",
        y="Count",
        color="Transaction Type",
        title="Transaction Count Comparison"
    )
    st.plotly_chart(fig, width="stretch")

# Transaction amount analysis
st.markdown("---")
st.subheader("💰 Transaction Amount Analysis")

fig = px.histogram(
    data,
    x="Amount",
    color="Class",
    nbins=50,
    title="Transaction Amount Distribution",
    labels={"Class": "0 = Genuine, 1 = Fraud"}
)

st.plotly_chart(fig, width="stretch")

# Fraud prediction using existing model
st.markdown("---")
st.subheader("🤖 Fraud Detection Prediction")

st.write("Select a transaction from the dataset to check its prediction.")

transaction_index = st.number_input(
    "Transaction Row Number",
    min_value=0,
    max_value=len(data) - 1,
    value=0,
    step=1
)

if st.button("Predict Transaction"):
    try:
        import joblib

        model_path = "models/random_forest_model.pkl"

        if not os.path.exists(model_path):
            st.error("Random Forest model file not found.")
        else:
            model = joblib.load(model_path)

            transaction = data.drop(columns=["Class"]).iloc[
                [int(transaction_index)]
            ]

            prediction = model.predict(transaction)[0]
            probability = model.predict_proba(transaction)[0][1]

            st.write("### Prediction Result")

            if prediction == 1:
                st.error("⚠️ Potential Fraud Detected!")
            else:
                st.success("✅ Transaction Classified as Genuine")

            st.metric(
                "Fraud Probability",
                f"{probability * 100:.2f}%"
            )

    except Exception as e:
        st.error(f"Prediction error: {e}")

# Footer
st.markdown("---")
st.caption("Financial Fraud Detection Project | Python | Machine Learning | Streamlit")