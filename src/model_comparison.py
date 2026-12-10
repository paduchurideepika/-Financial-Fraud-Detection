import pandas as pd
import matplotlib.pyplot as plt
import os

# Model performance data

results = {
    "Model": ["Logistic Regression", "Random Forest"],

    "Accuracy": [0.9753, 0.9995],

    "Precision": [0.0564, 0.9452],

    "Recall": [0.8737, 0.7263],

    "F1 Score": [0.1059, 0.8214]
}

df = pd.DataFrame(results)

print("=" * 60)
print("MACHINE LEARNING MODEL COMPARISON")
print("=" * 60)

print("\nMODEL PERFORMANCE TABLE")
print(df.to_string(index=False))

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Plot comparison

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1.1)

plt.xticks(rotation=0)
plt.legend(loc="lower right")

plt.tight_layout()

plt.savefig("reports/model_comparison.png")

plt.show()

# Save comparison table

df.to_csv(
    "reports/model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON COMPLETED!")
print("Comparison chart saved successfully.")
print("Comparison CSV saved successfully.")

print("=" * 60)