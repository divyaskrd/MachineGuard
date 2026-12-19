
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_FILE = BASE_DIR / "data" / "processed" / "train.csv"
TEST_FILE = BASE_DIR / "data" / "processed" / "test.csv"

MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# 2. Load datasets
train_df = pd.read_csv(TRAIN_FILE)
test_df = pd.read_csv(TEST_FILE)

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

target = "Machine failure"

X = train_df[features]
y = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

# 3. Create validation data from training data
X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 4. Preprocessing
numeric_features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

categorical_features = ["Type"]


def create_pipeline(model):

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])


# 5. Define ML algorithms
models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# 6. Train and compare using validation data
results = []
trained_models = {}

print("\n========== MODEL TRAINING ==========\n")

for name, algorithm in models.items():

    pipeline = create_pipeline(algorithm)

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)
    probabilities = pipeline.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )
    roc_auc = roc_auc_score(y_val, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": roc_auc
    })

    trained_models[name] = pipeline

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))


# 7. Compare validation results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by=["F1 Score", "Recall"],
    ascending=False
)

print("\n========== VALIDATION COMPARISON ==========")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison_validation.csv",
    index=False
)

# 8. Select best model using validation F1-score
best_name = results_df.iloc[0]["Model"]

print("\nSelected model:", best_name)

# 9. Retrain selected model on complete training data
best_model = create_pipeline(models[best_name])
best_model.fit(X, y)

# 10. Final evaluation on untouched test data
test_predictions = best_model.predict(X_test)
test_probabilities = best_model.predict_proba(X_test)[:, 1]

print("\n========== FINAL TEST RESULTS ==========")

print("Selected model:", best_name)

print("Accuracy:",
      round(accuracy_score(y_test, test_predictions), 4))

print("Precision:",
      round(precision_score(y_test, test_predictions, zero_division=0), 4))

print("Recall:",
      round(recall_score(y_test, test_predictions, zero_division=0), 4))

print("F1 Score:",
      round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("ROC-AUC:",
      round(roc_auc_score(y_test, test_probabilities), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["No Failure", "Failure"],
    zero_division=0
))

# 11. Save confusion matrix
display = ConfusionMatrixDisplay.from_predictions(
    y_test,
    test_predictions,
    display_labels=["No Failure", "Failure"],
    cmap="Blues"
)

plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

# 12. Save final trained model
joblib.dump(
    best_model,
    MODEL_DIR / "best_model.joblib"
)

print("\nBest model saved successfully!")
print("Location:", MODEL_DIR / "best_model.joblib")

print("\nMODEL TRAINING COMPLETED!")
