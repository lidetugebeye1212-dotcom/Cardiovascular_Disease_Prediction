
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cardio_cleaned.csv"
)

MODEL_DIR = PROJECT_ROOT / "models"

CONFUSION_DIR = (
    PROJECT_ROOT
    / "results"
    / "confusion_matrices"
)

ROC_DIR = (
    PROJECT_ROOT
    / "results"
    / "roc_curves"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
CONFUSION_DIR.mkdir(parents=True, exist_ok=True)
ROC_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\n========== LOADING DATASET ==========")

data = pd.read_csv(DATA_PATH)

X = data.drop(columns=["cardio"])
y = data["cardio"]

print("Dataset shape:", data.shape)
print("Input features:", X.shape)
print("Target:", y.shape)


# ==========================================
# 3. DEFINE FEATURE TYPES
# ==========================================

numeric_features = [
    "age_years",
    "height",
    "weight",
    "bmi",
    "ap_hi",
    "ap_lo"
]

categorical_features = [
    "gender",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active"
]


# ==========================================
# 4. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. BUILD PREPROCESSING PIPELINE
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 6. DEFINE MACHINE-LEARNING MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 7. TRAIN AND EVALUATE MODELS
# ==========================================

results = []
trained_models = {}

print("\n========== MODEL TRAINING STARTED ==========")

for model_name, classifier in models.items():

    print(f"\nTraining {model_name}...")

    # Combine preprocessing and classifier
    pipeline = Pipeline(
    steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ]
)

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict test labels
    y_pred = pipeline.predict(X_test)

    # Predict positive-class probabilities
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "ROC-AUC": roc_auc
    })

    # Store trained model
    trained_models[model_name] = pipeline

    # Save trained model
    model_filename = (
        model_name.lower().replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        pipeline,
        MODEL_DIR / model_filename
    )

    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease", "Disease"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()

    confusion_filename = (
        model_name.lower().replace(" ", "_")
        + "_confusion_matrix.png"
    )

    plt.savefig(
        CONFUSION_DIR / confusion_filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"{model_name} training completed.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")


# ==========================================
# 8. SAVE MODEL COMPARISON RESULTS
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
)

results_path = (
    PROJECT_ROOT
    / "results"
    / "model_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))


# ==========================================
# 9. PLOT ROC CURVES
# ==========================================

plt.figure(figsize=(9, 7))

for model_name, pipeline in trained_models.items():

    RocCurveDisplay.from_estimator(
        pipeline,
        X_test,
        y_test,
        name=model_name,
        ax=plt.gca()
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

roc_path = ROC_DIR / "model_comparison_roc.png"

plt.savefig(
    roc_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n========== SAVED FILES ==========")

print("Trained models:", MODEL_DIR)
print("Model comparison:", results_path)
print("Confusion matrices:", CONFUSION_DIR)
print("ROC curve:", roc_path)

print("\n========== STEP 7 COMPLETED ==========")
