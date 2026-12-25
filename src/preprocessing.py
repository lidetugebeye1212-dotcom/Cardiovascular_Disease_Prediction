
# ============================================================
# PROJECT: Cardiovascular Disease Risk Prediction
# FILE: src/preprocessing.py
# PURPOSE: Clean and prepare the cardiovascular disease dataset
# ============================================================

from pathlib import Path

import pandas as pd


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = (
    PROJECT_DIR / "dataset" / "cardio_train.csv"
)

PROCESSED_DIR = PROJECT_DIR / "dataset" / "processed"

CLEAN_DATA_PATH = (
    PROCESSED_DIR / "cardio_cleaned.csv"
)

RESULTS_DIR = PROJECT_DIR / "results"

CLEANING_REPORT_PATH = (
    RESULTS_DIR / "cleaning_report.csv"
)


# ------------------------------------------------------------
# 2. EXPECTED DATASET COLUMNS
# ------------------------------------------------------------

EXPECTED_COLUMNS = [
    "id",
    "age",
    "gender",
    "height",
    "weight",
    "ap_hi",
    "ap_lo",
    "cholesterol",
    "gluc",
    "smoke",
    "alco",
    "active",
    "cardio"
]


# ------------------------------------------------------------
# 3. CLEANING REPORT
# ------------------------------------------------------------

cleaning_report = []


def record_cleaning_step(step_name, before, after):

    removed = before - after

    cleaning_report.append({
        "step": step_name,
        "records_before": before,
        "records_after": after,
        "records_removed": removed
    })

    print(
        f"{step_name}: "
        f"{removed} records removed"
    )


# ------------------------------------------------------------
# 4. LOAD RAW DATASET
# ------------------------------------------------------------

def load_raw_data():

    if not RAW_DATA_PATH.exists():

        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    data = pd.read_csv(
        RAW_DATA_PATH,
        sep=";"
    )

    print("\n========== RAW DATASET ==========")

    print("Original records:", len(data))

    missing_columns = (
        set(EXPECTED_COLUMNS) - set(data.columns)
    )

    if missing_columns:

        raise ValueError(
            f"Missing expected columns: {missing_columns}"
        )

    return data


# ------------------------------------------------------------
# 5. CONVERT NUMERIC COLUMNS
# ------------------------------------------------------------

def convert_numeric_columns(data):

    numeric_columns = [
        "id",
        "age",
        "gender",
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        "cardio"
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    return data


# ------------------------------------------------------------
# 6. REMOVE EXACT DUPLICATE RECORDS
# ------------------------------------------------------------

def remove_duplicates(data):

    before = len(data)

    data = data.drop_duplicates().copy()

    after = len(data)

    record_cleaning_step(
        "Exact duplicate removal",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 7. REMOVE RECORDS WITH MISSING TARGET
# ------------------------------------------------------------

def remove_missing_target(data):

    before = len(data)

    data = data.dropna(
        subset=["cardio"]
    ).copy()

    after = len(data)

    record_cleaning_step(
        "Missing target removal",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 8. REMOVE INVALID TARGET VALUES
# ------------------------------------------------------------

def validate_target(data):

    before = len(data)

    data = data[
        data["cardio"].isin([0, 1])
    ].copy()

    after = len(data)

    record_cleaning_step(
        "Invalid target removal",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 9. VALIDATE AGE
# ------------------------------------------------------------

def validate_age(data):

    before = len(data)

    age_years = data["age"] / 365.25

    valid = (
        age_years.isna()
        | age_years.between(18, 100)
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Age validation (18-100 years)",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 10. VALIDATE HEIGHT
# ------------------------------------------------------------

def validate_height(data):

    before = len(data)

    valid = (
        data["height"].isna()
        | data["height"].between(120, 220)
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Height validation (120-220 cm)",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 11. VALIDATE WEIGHT
# ------------------------------------------------------------

def validate_weight(data):

    before = len(data)

    valid = (
        data["weight"].isna()
        | data["weight"].between(30, 200)
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Weight validation (30-200 kg)",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 12. VALIDATE SYSTOLIC BLOOD PRESSURE
# ------------------------------------------------------------

def validate_systolic_bp(data):

    before = len(data)

    valid = (
        data["ap_hi"].isna()
        | data["ap_hi"].between(70, 240)
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Systolic BP validation (70-240)",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 13. VALIDATE DIASTOLIC BLOOD PRESSURE
# ------------------------------------------------------------

def validate_diastolic_bp(data):

    before = len(data)

    valid = (
        data["ap_lo"].isna()
        | data["ap_lo"].between(40, 160)
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Diastolic BP validation (40-160)",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 14. VALIDATE BLOOD PRESSURE RELATIONSHIP
# ------------------------------------------------------------

def validate_bp_relationship(data):

    before = len(data)

    valid = (
        data["ap_hi"].isna()
        | data["ap_lo"].isna()
        | (data["ap_hi"] > data["ap_lo"])
    )

    data = data[valid].copy()

    after = len(data)

    record_cleaning_step(
        "Systolic and diastolic consistency",
        before,
        after
    )

    return data


# ------------------------------------------------------------
# 15. VALIDATE CATEGORICAL FEATURES
# ------------------------------------------------------------

def validate_categories(data):

    category_rules = {
        "gender": [1, 2],
        "cholesterol": [1, 2, 3],
        "gluc": [1, 2, 3],
        "smoke": [0, 1],
        "alco": [0, 1],
        "active": [0, 1]
    }

    for column, valid_values in category_rules.items():

        invalid = (
            data[column].notna()
            & ~data[column].isin(valid_values)
        )

        invalid_count = int(invalid.sum())

        # Replace invalid category codes with missing values.
        # These will be imputed inside the training pipeline later.
        data.loc[invalid, column] = float("nan")

        print(
            f"{column}: "
            f"{invalid_count} invalid values converted to missing"
        )

    return data


# ------------------------------------------------------------
# 16. CONVERT AGE TO YEARS
# ------------------------------------------------------------

def convert_age_to_years(data):

    data = data.copy()

    data["age_years"] = (
        data["age"] / 365.25
    )

    # Remove the original age column after conversion.
    data = data.drop(
        columns=["age"]
    )

    return data


# ------------------------------------------------------------
# 17. CALCULATE BODY MASS INDEX
# ------------------------------------------------------------

def calculate_bmi(data):

    data = data.copy()

    height_meters = (
        data["height"] / 100
    )

    data["bmi"] = (
        data["weight"] / (height_meters ** 2)
    )

    return data


# ------------------------------------------------------------
# 18. DROP PATIENT IDENTIFIER
# ------------------------------------------------------------

def remove_identifier(data):

    data = data.drop(
        columns=["id"]
    )

    return data


# ------------------------------------------------------------
# 19. REPORT MISSING VALUES
# ------------------------------------------------------------

def show_missing_values(data):

    print("\n========== MISSING VALUES AFTER CLEANING ==========")

    print(data.isnull().sum())


# ------------------------------------------------------------
# 20. SAVE CLEANED DATASET
# ------------------------------------------------------------

def save_cleaned_data(data):

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(
        CLEAN_DATA_PATH,
        index=False
    )

    print("\nCleaned dataset saved to:")
    print(CLEAN_DATA_PATH)


# ------------------------------------------------------------
# 21. SAVE CLEANING REPORT
# ------------------------------------------------------------

def save_cleaning_report():

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = pd.DataFrame(
        cleaning_report
    )

    report.to_csv(
        CLEANING_REPORT_PATH,
        index=False
    )

    print("\nCleaning report saved to:")
    print(CLEANING_REPORT_PATH)

    print("\n========== CLEANING SUMMARY ==========")

    print(report.to_string(index=False))


# ------------------------------------------------------------
# 22. MAIN PREPROCESSING FUNCTION
# ------------------------------------------------------------

def preprocess_data():

    global cleaning_report

    cleaning_report = []

    data = load_raw_data()

    raw_record_count = len(data)

    data = convert_numeric_columns(data)

    data = remove_duplicates(data)

    data = remove_missing_target(data)

    data = validate_target(data)

    data = validate_age(data)

    data = validate_height(data)

    data = validate_weight(data)

    data = validate_systolic_bp(data)

    data = validate_diastolic_bp(data)

    data = validate_bp_relationship(data)

    data = validate_categories(data)

    data = convert_age_to_years(data)

    data = calculate_bmi(data)

    data = remove_identifier(data)

    show_missing_values(data)

    save_cleaned_data(data)

    save_cleaning_report()

    print("\n========== PREPROCESSING COMPLETED ==========")

    print("Original records:", raw_record_count)

    print("Cleaned records:", len(data))

    print(
        "Removed records:",
        raw_record_count - len(data)
    )

    print("Final columns:")
    print(data.columns.tolist())

    return data


# ------------------------------------------------------------
# 23. PROGRAM ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":

    preprocess_data()
