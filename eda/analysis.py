
# ============================================================
# PROJECT: Cardiovascular Disease Risk Prediction
# FILE: eda/analysis.py
# PURPOSE: Exploratory Data Analysis and visualization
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
# 2. VISUALIZATION SETTINGS
# ------------------------------------------------------------

sns.set_theme(style="whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["figure.dpi"] = 100


# ------------------------------------------------------------
# 3. LOAD DATASET
# ------------------------------------------------------------

def load_data():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    data = pd.read_csv(DATASET_PATH, sep=";")

    # Convert age from days to years for analysis
    data["age_years"] = data["age"] / 365.25

    # Calculate BMI for exploratory analysis
    height_m = data["height"] / 100

    data["bmi"] = data["weight"] / (height_m ** 2)

    return data


# ------------------------------------------------------------
# 4. GENERAL DATASET INFORMATION
# ------------------------------------------------------------

def general_information(data):

    print("\n========== DATASET INFORMATION ==========")

    print("Dataset shape:", data.shape)

    print("\nColumn names:")
    print(data.columns.tolist())

    print("\nData types:")
    print(data.dtypes)

    print("\nMissing values:")
    print(data.isnull().sum())

    print("\nDuplicate records:", data.duplicated().sum())


# ------------------------------------------------------------
# 5. DESCRIPTIVE STATISTICS
# ------------------------------------------------------------

def descriptive_statistics(data):

    print("\n========== DESCRIPTIVE STATISTICS ==========")

    columns = [
        "age_years",
        "height",
        "weight",
        "bmi",
        "ap_hi",
        "ap_lo"
    ]

    print(data[columns].describe().round(2))


# ------------------------------------------------------------
# 6. TARGET VARIABLE DISTRIBUTION
# ------------------------------------------------------------

def target_distribution(data):

    counts = data["cardio"].value_counts().sort_index()

    print("\n========== TARGET DISTRIBUTION ==========")
    print(counts)

    print("\nTarget percentages:")
    print(
        data["cardio"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )

    plt.figure()

    sns.countplot(
        data=data,
        x="cardio"
    )

    plt.title("Cardiovascular Disease Distribution")
    plt.xlabel("Cardiovascular Disease (0 = No, 1 = Yes)")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "target_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 7. AGE DISTRIBUTION
# ------------------------------------------------------------

def age_distribution(data):

    plt.figure()

    sns.histplot(
        data=data,
        x="age_years",
        bins=30,
        kde=True
    )

    plt.title("Age Distribution of Patients")
    plt.xlabel("Age (Years)")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "age_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 8. GENDER DISTRIBUTION
# ------------------------------------------------------------

def gender_distribution(data):

    plt.figure()

    sns.countplot(
        data=data,
        x="gender"
    )

    plt.title("Gender Distribution")
    plt.xlabel("Gender Code")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "gender_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 9. CHOLESTEROL AND GLUCOSE DISTRIBUTION
# ------------------------------------------------------------

def health_measurement_distribution(data):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.countplot(
        data=data,
        x="cholesterol",
        ax=axes[0]
    )

    axes[0].set_title("Cholesterol Category Distribution")
    axes[0].set_xlabel("Cholesterol Category")
    axes[0].set_ylabel("Number of Records")

    sns.countplot(
        data=data,
        x="gluc",
        ax=axes[1]
    )

    axes[1].set_title("Glucose Category Distribution")
    axes[1].set_xlabel("Glucose Category")
    axes[1].set_ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cholesterol_glucose_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 10. BLOOD PRESSURE DISTRIBUTION
# ------------------------------------------------------------

def blood_pressure_distribution(data):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(
        data=data,
        x="ap_hi",
        bins=40,
        ax=axes[0]
    )

    axes[0].set_title("Systolic Blood Pressure Distribution")
    axes[0].set_xlabel("Systolic Blood Pressure")
    axes[0].set_ylabel("Number of Records")

    sns.histplot(
        data=data,
        x="ap_lo",
        bins=40,
        ax=axes[1]
    )

    axes[1].set_title("Diastolic Blood Pressure Distribution")
    axes[1].set_xlabel("Diastolic Blood Pressure")
    axes[1].set_ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "blood_pressure_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 11. BMI DISTRIBUTION
# ------------------------------------------------------------

def bmi_distribution(data):

    plt.figure()

    sns.histplot(
        data=data,
        x="bmi",
        bins=40,
        kde=True
    )

    plt.title("Body Mass Index Distribution")
    plt.xlabel("BMI (kg/m²)")
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "bmi_distribution.png"
    )

    plt.close()


# ------------------------------------------------------------
# 12. AGE AND CARDIOVASCULAR DISEASE
# ------------------------------------------------------------

def age_by_disease(data):

    plt.figure()

    sns.boxplot(
        data=data,
        x="cardio",
        y="age_years"
    )

    plt.title("Age Distribution by Cardiovascular Disease Class")
    plt.xlabel("Cardiovascular Disease (0 = No, 1 = Yes)")
    plt.ylabel("Age (Years)")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "age_by_disease.png"
    )

    plt.close()


# ------------------------------------------------------------
# 13. BLOOD PRESSURE AND CARDIOVASCULAR DISEASE
# ------------------------------------------------------------

def blood_pressure_by_disease(data):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.boxplot(
        data=data,
        x="cardio",
        y="ap_hi",
        ax=axes[0]
    )

    axes[0].set_title("Systolic BP by Disease Class")
    axes[0].set_xlabel("Cardio Class")
    axes[0].set_ylabel("Systolic BP")

    sns.boxplot(
        data=data,
        x="cardio",
        y="ap_lo",
        ax=axes[1]
    )

    axes[1].set_title("Diastolic BP by Disease Class")
    axes[1].set_xlabel("Cardio Class")
    axes[1].set_ylabel("Diastolic BP")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "blood_pressure_by_disease.png"
    )

    plt.close()


# ------------------------------------------------------------
# 14. CHOLESTEROL AND CARDIOVASCULAR DISEASE
# ------------------------------------------------------------

def cholesterol_by_disease(data):

    plt.figure()

    sns.countplot(
        data=data,
        x="cholesterol",
        hue="cardio"
    )

    plt.title("Cholesterol Categories by Disease Class")
    plt.xlabel("Cholesterol Category")
    plt.ylabel("Number of Records")
    plt.legend(title="Cardio Class")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cholesterol_by_disease.png"
    )

    plt.close()


# ------------------------------------------------------------
# 15. LIFESTYLE FEATURES AND DISEASE
# ------------------------------------------------------------

def lifestyle_by_disease(data):

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    features = ["smoke", "alco", "active"]

    titles = [
        "Smoking by Disease Class",
        "Alcohol Intake by Disease Class",
        "Physical Activity by Disease Class"
    ]

    for ax, feature, title in zip(axes, features, titles):

        sns.countplot(
            data=data,
            x=feature,
            hue="cardio",
            ax=ax
        )

        ax.set_title(title)
        ax.set_xlabel(feature)
        ax.set_ylabel("Number of Records")
        ax.legend(title="Cardio Class")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "lifestyle_by_disease.png"
    )

    plt.close()


# ------------------------------------------------------------
# 16. MAIN FUNCTION
# ------------------------------------------------------------

def main():

    print("CARDIOVASCULAR DISEASE EXPLORATORY DATA ANALYSIS")

    data = load_data()

    general_information(data)

    descriptive_statistics(data)

    target_distribution(data)

    age_distribution(data)

    gender_distribution(data)

    health_measurement_distribution(data)

    blood_pressure_distribution(data)

    bmi_distribution(data)

    age_by_disease(data)

    blood_pressure_by_disease(data)

    cholesterol_by_disease(data)

    lifestyle_by_disease(data)

    print("\nEDA COMPLETED SUCCESSFULLY!")

    print("Graphs saved in:", RESULTS_DIR)


# ------------------------------------------------------------
# 17. PROGRAM ENTRY POINT
# ------------------------------------------------------------

if __name__ == "__main__":
    main()
