
# ============================================================
# PROJECT: Cardiovascular Disease Risk Prediction
# FILE: src/explore_dataset.py
# PURPOSE: Load and understand the original dataset
# ============================================================

from pathlib import Path
import pandas as pd


# 1. Find the main project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 2. Define the dataset location
DATASET_PATH = PROJECT_DIR / "dataset" / "cardio_train.csv"


# 3. Load the dataset
def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}\n"
            "Please put cardio_train.csv inside the dataset folder."
        )

    data = pd.read_csv(DATASET_PATH, sep=";")

    return data


# 4. Display the first five records
def show_first_records(data):
    print("\n========== FIRST FIVE RECORDS ==========")
    print(data.head())


# 5. Display the dataset dimensions
def show_dataset_shape(data):
    print("\n========== DATASET SHAPE ==========")
    print("Number of rows:", data.shape[0])
    print("Number of columns:", data.shape[1])


# 6. Display column names
def show_column_names(data):
    print("\n========== COLUMN NAMES ==========")
    print(data.columns.tolist())


# 7. Display data types and non-null counts
def show_dataset_information(data):
    print("\n========== DATASET INFORMATION ==========")
    data.info()


# 8. Check missing values
def show_missing_values(data):
    print("\n========== MISSING VALUES ==========")
    print(data.isnull().sum())


# 9. Display statistical summary
def show_statistical_summary(data):
    print("\n========== STATISTICAL SUMMARY ==========")
    print(data.describe())


# 10. Display target class distribution
def show_target_distribution(data):
    print("\n========== TARGET DISTRIBUTION ==========")

    if "cardio" not in data.columns:
        print("Target column 'cardio' was not found.")
        return

    print(data["cardio"].value_counts().sort_index())

    print("\nTarget percentages:")
    print(
        data["cardio"]
        .value_counts(normalize=True)
        .sort_index()
        .mul(100)
        .round(2)
    )


# 11. Main function
def main():
    print("CARDIOVASCULAR DISEASE DATASET EXPLORATION")

    data = load_dataset()

    show_first_records(data)
    show_dataset_shape(data)
    show_column_names(data)
    show_dataset_information(data)
    show_missing_values(data)
    show_statistical_summary(data)
    show_target_distribution(data)

    print("\nDataset exploration completed successfully.")


# 12. Run the program
if __name__ == "__main__":
    main()
