
import pandas as pd
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

RAW_FILE = BASE_DIR / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "ai4i2020_cleaned.csv"

# Create processed folder if it doesn't exist
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

print("\n========== MachineGuard ==========")
print("      DATA UNDERSTANDING")
print("===================================\n")

# 1. Load original dataset
df = pd.read_csv(RAW_FILE)

print("1. DATASET INFORMATION")
print("----------------------")
print("Dataset shape:", df.shape)
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])

# 2. Display column names
print("\n2. COLUMN NAMES")
print("---------------")
for column in df.columns:
    print("-", column)

# 3. Data types
print("\n3. DATA TYPES")
print("-------------")
print(df.dtypes)

# 4. Missing values
print("\n4. MISSING VALUES")
print("-----------------")
print(df.isnull().sum())

print("Total missing values:", df.isnull().sum().sum())

# 5. Duplicate records
print("\n5. DUPLICATE RECORDS")
print("--------------------")
print("Duplicate rows:", df.duplicated().sum())

# 6. Statistical summary
print("\n6. STATISTICAL SUMMARY")
print("----------------------")
print(df.describe().round(2).to_string())

# 7. Machine failure analysis
print("\n7. MACHINE FAILURE DISTRIBUTION")
print("--------------------------------")
print(df["Machine failure"].value_counts())

print("\nFailure percentage:")
print((df["Machine failure"].value_counts(normalize=True) * 100).round(2))

# 8. Failure categories
failure_columns = ["TWF", "HDF", "PWF", "OSF", "RNF"]

print("\n8. FAILURE CATEGORY COUNTS")
print("--------------------------")
print(df[failure_columns].sum())

# 9. Clean dataset
print("\n9. DATA CLEANING")
print("----------------")

original_rows = len(df)

# Remove duplicate rows
df_cleaned = df.drop_duplicates().copy()

# Remove missing values if any
df_cleaned = df_cleaned.dropna().copy()

# Remove unnecessary identifier columns
df_cleaned = df_cleaned.drop(
    columns=["UDI", "Product ID"],
    errors="ignore"
)

print("Original rows:", original_rows)
print("Cleaned rows:", len(df_cleaned))
print("Removed rows:", original_rows - len(df_cleaned))

# 10. Save cleaned dataset
df_cleaned.to_csv(CLEAN_FILE, index=False)

print("\n10. CLEANED DATASET SAVED")
print("-------------------------")
print("Saved at:", CLEAN_FILE)
print("Final shape:", df_cleaned.shape)

print("\nData preprocessing completed successfully!")
