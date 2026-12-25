
# ============================================================
# PROJECT: Cardiovascular Disease Risk Prediction
# FILE: eda/correlation.py
# PURPOSE: Analyze correlations between selected features
# ============================================================

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ------------------------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = PROJECT_DIR / "dataset" / "cardio_train.csv"

RESULTS_DIR = PROJECT_DIR / "results" / "eda"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------
# 2. LOAD DATASET
# ------------------------------------------------------------

def load_data():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH, sep=";")

    data["age_years"] = data["age"] / 365.25

    data["bmi"] = (
        data["weight"] /
        ((data["height"] / 100) ** 2)
    )

    return data


# ------------------------------------------------------------
# 3. SELECT VARIABLES
# ------------------------------------------------------------

def select_features(data):

    selected_columns = [
        "age_years",
        "height",
        "weight",
        "bmi",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active",
        "cardio"
    ]

    return data[selected_columns]


# ------------------------------------------------------------
# 4. CALCULATE CORRELATION
# ------------------------------------------------------------

def calculate_correlation(data):

    correlation_matrix = data.corr(method="pearson")

    print("\n========== CORRELATION MATRIX ==========")

    print(correlation_matrix.round(3))

    return correlation_matrix


# ------------------------------------------------------------
# 5. CREATE CORRELATION HEATMAP
# ------------------------------------------------------------

def create_heatmap(correlation_matrix):

    plt.figure(figsize=(12, 9))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5
    )

    plt.title("Correlation Heatmap of Cardiovascular Dataset")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "correlation_heatmap.png"
    )

    plt.close()


# ------------------------------------------------------------
# 6. ANALYZE CORRELATION WITH TARGET
# ------------------------------------------------------------

def target_correlation(correlation_matrix):

    target_relationship = (
        correlation_matrix["cardio"]
        .drop("cardio")
        .sort_values(ascending=False)
    )

    print("\n========== CORRELATION WITH CARDIO ==========")

    print(target_relationship.round(3))

    return target_relationship


# ------------------------------------------------------------
# 7. SAVE CORRELATION RESULTS
# ------------------------------------------------------------

def save_correlation(correlation_matrix, target_relationship):

    correlation_matrix.to_csv(
        RESULTS_DIR / "correlation_matrix.csv"
    )

    target_relationship.to_csv(
        RESULTS_DIR / "target_correlations.csv",
        header=["correlation"]
    )


# ------------------------------------------------------------
# 8. MAIN FUNCTION
# ------------------------------------------------------------

def main():

    print("CARDIOVASCULAR DISEASE CORRELATION ANALYSIS")

    data = load_data()

    selected_data = select_features(data)

    correlation_matrix = calculate_correlation(selected_data)

    create_heatmap(correlation_matrix)

    target_relationship = target_correlation(correlation_matrix)

    save_correlation(
        correlation_matrix,
        target_relationship
    )

    print("\nCORRELATION ANALYSIS COMPLETED!")

    print("Results saved in:", RESULTS_DIR)


# ------------------------------------------------------------
# 9. PROGRAM ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":
    main()
