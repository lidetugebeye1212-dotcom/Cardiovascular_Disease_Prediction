
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

models = {
    "Random Forest": joblib.load(
        MODEL_DIR / "random_forest.joblib"
    ),

    "XGBoost": joblib.load(
        MODEL_DIR / "xgboost.joblib"
    )
}


# ==========================================
# 3. EXTRACT FEATURE IMPORTANCE
# ==========================================

importance_results = []

for model_name, pipeline in models.items():

    preprocessor = pipeline.named_steps["preprocessor"]

    classifier = pipeline.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    importances = classifier.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df["Model"] = model_name

    importance_results.append(importance_df)

    # Display top 10 features
    print(f"\n========== {model_name} ==========")

    print(
        importance_df.head(10).to_string(index=False)
    )

    # Plot top 10 features
    top_features = importance_df.head(10).sort_values(
        by="Importance"
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.title(f"{model_name} - Top 10 Feature Importance")
    plt.xlabel("Importance")
    plt.ylabel("Feature")

    plt.tight_layout()

    filename = (
        model_name.lower().replace(" ", "_")
        + "_feature_importance.png"
    )

    plt.savefig(
        RESULTS_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ==========================================
# 4. SAVE FEATURE IMPORTANCE
# ==========================================

combined_results = pd.concat(
    importance_results,
    ignore_index=True
)

combined_results.to_csv(
    RESULTS_DIR / "feature_importance.csv",
    index=False
)

print("\nFeature importance saved successfully.")

print(
    "File:",
    RESULTS_DIR / "feature_importance.csv"
)
