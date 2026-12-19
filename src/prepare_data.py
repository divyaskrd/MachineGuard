
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "ai4i2020_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

# Load cleaned dataset
df = pd.read_csv(DATA_FILE)

# Select input features
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target = "Machine failure"

X = df[features]
y = df[target]

# Split data: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Combine features and target for saving
train_data = X_train.copy()
train_data[target] = y_train

test_data = X_test.copy()
test_data[target] = y_test

# Save datasets
train_data.to_csv(OUTPUT_DIR / "train.csv", index=False)
test_data.to_csv(OUTPUT_DIR / "test.csv", index=False)

print("\n========== DATA PREPARATION ==========")

print("\nOriginal dataset:", df.shape)
print("Training dataset:", train_data.shape)
print("Testing dataset:", test_data.shape)

print("\nTraining target distribution:")
print(y_train.value_counts())

print("\nTesting target distribution:")
print(y_test.value_counts())

print("\nTraining failure percentage:")
print((y_train.value_counts(normalize=True) * 100).round(2))

print("\nTesting failure percentage:")
print((y_test.value_counts(normalize=True) * 100).round(2))

print("\nInput features:", features)
print("Target:", target)

print("\nData preparation completed successfully!")
