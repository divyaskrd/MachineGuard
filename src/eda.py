
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "ai4i2020_cleaned.csv"
FIGURE_DIR = BASE_DIR / "reports" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_FILE)

sns.set_theme(style="whitegrid")

print("\n========== MachineGuard  EDA ==========\n")

# 1. Machine failure distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="Machine failure")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.savefig(FIGURE_DIR / "failure_distribution.png")
plt.show()

# 2. Sensor parameter distributions
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

df[features].hist(figsize=(12, 9), bins=30, edgecolor="black")
plt.suptitle("Distribution of Machine Sensor Parameters")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "sensor_distributions.png")
plt.show()

# 3. Failure vs sensor parameters
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()

for i, feature in enumerate(features):
    sns.boxplot(
        data=df,
        x="Machine failure",
        y=feature,
        ax=axes[i]
    )
    axes[i].set_title(feature)

axes[5].axis("off")
plt.suptitle("Sensor Parameters vs Machine Failure")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "failure_vs_sensors.png")
plt.show()

# 4. Machine type failure analysis
failure_by_type = (
    df.groupby("Type")["Machine failure"]
    .agg(["sum", "count", "mean"])
)

failure_by_type["failure_percentage"] = (
    failure_by_type["mean"] * 100
)

print("\nFAILURE ANALYSIS BY MACHINE TYPE")
print(failure_by_type.round(2))

plt.figure(figsize=(7, 5))
sns.barplot(
    data=df,
    x="Type",
    y="Machine failure",
    errorbar=None
)
plt.title("Failure Rate by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate")
plt.savefig(FIGURE_DIR / "failure_by_type.png")
plt.show()

# 5. Correlation heatmap
# Failure category columns are excluded from this heatmap
# because they are not valid prediction inputs.
correlation_features = features + ["Machine failure"]

plt.figure(figsize=(10, 7))
correlation = df[correlation_features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Sensor Parameters Correlation Heatmap")
plt.tight_layout()
plt.savefig(FIGURE_DIR / "correlation_heatmap.png")
plt.show()

# 6. Failure category analysis
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

failure_counts = df[failure_columns].sum().sort_values(
    ascending=False
)

print("\nFAILURE CATEGORY COUNTS")
print(failure_counts)

plt.figure(figsize=(8, 5))
sns.barplot(
    x=failure_counts.index,
    y=failure_counts.values
)

plt.title("Machine Failure Categories")
plt.xlabel("Failure Category")
plt.ylabel("Number of Records")
plt.savefig(FIGURE_DIR / "failure_categories.png")
plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved in:", FIGURE_DIR)
