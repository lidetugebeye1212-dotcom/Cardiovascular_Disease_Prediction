
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# ==========================================
# 1. PROJECT PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "cardio_cleaned.csv"
)


# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

data = pd.read_csv(DATA_PATH)

print("\n========== DATASET LOADED ==========")
print("Dataset shape:", data.shape)


# ==========================================
# 3. SEPARATE FEATURES AND TARGET
# ==========================================

X = data.drop(columns=["cardio"])
y = data["cardio"]

print("\nInput features shape:", X.shape)
print("Target shape:", y.shape)


# ==========================================
# 4. DEFINE FEATURE TYPES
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
# 5. SPLIT DATASET
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== TRAIN-TEST SPLIT ==========")
print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)
print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)


# ==========================================
# 6. NUMERICAL PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)


# ==========================================
# 7. CATEGORICAL PREPROCESSING
# ==========================================

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)


# ==========================================
# 8. COMBINE PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_transformer, numeric_features),
        ("categorical", categorical_transformer, categorical_features)
    ]
)


# ==========================================
# 9. FIT USING TRAINING DATA ONLY
# ==========================================

X_train_prepared = preprocessor.fit_transform(X_train)

X_test_prepared = preprocessor.transform(X_test)


# ==========================================
# 10. DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE PREPARATION ==========")

print("Original training shape:", X_train.shape)
print("Prepared training shape:", X_train_prepared.shape)

print("Original testing shape:", X_test.shape)
print("Prepared testing shape:", X_test_prepared.shape)

feature_names = preprocessor.get_feature_names_out()

print("\nPrepared feature names:")
for feature in feature_names:
    print(feature)


# ==========================================
# 11. DISPLAY TARGET DISTRIBUTION
# ==========================================

print("\n========== TARGET DISTRIBUTION ==========")

print("Training target:")
print(y_train.value_counts(normalize=True).sort_index())

print("\nTesting target:")
print(y_test.value_counts(normalize=True).sort_index())


print("\n========== STEP 6 COMPLETED ==========")
