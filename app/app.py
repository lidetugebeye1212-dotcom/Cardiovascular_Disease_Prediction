
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Cardiovascular Disease Prediction",
    page_icon="❤️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATHS = {
    "XGBoost": BASE_DIR / "models" / "xgboost.joblib",
    "Random Forest": BASE_DIR / "models" / "random_forest.joblib",
    "Logistic Regression": BASE_DIR / "models" / "logistic_regression.joblib"
}

RESULTS_PATH = BASE_DIR / "results" / "model_comparison.csv"

RF_IMPORTANCE_PATH = (
    BASE_DIR / "results" / "random_forest_feature_importance.png"
)

XGB_IMPORTANCE_PATH = (
    BASE_DIR / "results" / "xgboost_feature_importance.png"
)


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


# ==========================================
# 3. HOME PAGE
# ==========================================

def home_page():

    st.title("❤️ Cardiovascular Disease Prediction System")

    st.subheader("Using Machine Learning")

    st.write(
        """
        Welcome to the Cardiovascular Disease Risk Prediction System.

        This application uses machine learning algorithms to estimate
        the likelihood of cardiovascular disease based on patient
        health and lifestyle information.
        """
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", "68,612")
    col2.metric("Machine Learning Models", "3")
    col3.metric("Best ROC-AUC", "79.98%")

    st.divider()

    st.subheader("Machine Learning Algorithms")

    st.write("1. Logistic Regression")
    st.write("2. Random Forest")
    st.write("3. XGBoost")

    st.info(
        """
        Academic project only. Predictions are experimental
        and must not be used as a medical diagnosis.
        """
    )


# ==========================================
# 4. PATIENT PREDICTION PAGE
# ==========================================

def prediction_page():

    st.title("Patient Information and Prediction")

    st.header("Choose Prediction Model")

    selected_model = st.radio(
        "Select a machine learning algorithm:",
        options=[
            "XGBoost",
            "Random Forest",
            "Logistic Regression"
        ],
        index=0,
        horizontal=True
    )

    st.success(f"Selected model: {selected_model}")

    st.caption(
        "XGBoost is selected by default because it achieved "
        "the highest ROC-AUC in the model evaluation."
    )

    st.divider()

    st.write("Enter patient information below.")

    with st.form("patient_information_form"):

        st.subheader("Basic Information")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age (years)",
                min_value=18,
                max_value=100,
                value=40
            )

            gender = st.selectbox(
                "Gender (dataset code)",
                options=[1, 2],
                format_func=lambda x: f"Code {x}"
            )

        with col2:

            height = st.number_input(
                "Height (cm)",
                min_value=100.0,
                max_value=250.0,
                value=170.0
            )

            weight = st.number_input(
                "Weight (kg)",
                min_value=30.0,
                max_value=200.0,
                value=70.0
            )

        st.divider()

        st.subheader("Blood Pressure")

        col3, col4 = st.columns(2)

        with col3:

            ap_hi = st.number_input(
                "Systolic Blood Pressure",
                min_value=60,
                max_value=250,
                value=120
            )

        with col4:

            ap_lo = st.number_input(
                "Diastolic Blood Pressure",
                min_value=40,
                max_value=200,
                value=80
            )

        st.divider()

        st.subheader("Medical Information")

        col5, col6 = st.columns(2)

        with col5:

            cholesterol = st.selectbox(
                "Cholesterol Level",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }[x]
            )

        with col6:

            gluc = st.selectbox(
                "Glucose Level",
                options=[1, 2, 3],
                format_func=lambda x: {
                    1: "Normal",
                    2: "Above Normal",
                    3: "Well Above Normal"
                }[x]
            )

        st.divider()

        st.subheader("Lifestyle Information")

        col7, col8, col9 = st.columns(3)

        with col7:

            smoke = st.selectbox(
                "Does the patient smoke?",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

        with col8:

            alco = st.selectbox(
                "Does the patient consume alcohol?",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

        with col9:

            active = st.selectbox(
                "Is the patient physically active?",
                [0, 1],
                format_func=lambda x: "No" if x == 0 else "Yes"
            )

        submitted = st.form_submit_button(
            "Predict Cardiovascular Disease",
            width="stretch"
        )

    if submitted:

        if ap_hi <= ap_lo:

            st.error(
                "Systolic blood pressure must be greater "
                "than diastolic blood pressure."
            )

        else:

            bmi = weight / ((height / 100) ** 2)

            patient_data = pd.DataFrame([{
                "age_years": age,
                "height": height,
                "weight": weight,
                "ap_hi": ap_hi,
                "ap_lo": ap_lo,
                "gender": gender,
                "cholesterol": cholesterol,
                "gluc": gluc,
                "smoke": smoke,
                "alco": alco,
                "active": active,
                "bmi": bmi
            }])

            model_path = MODEL_PATHS[selected_model]

            model = load_model(str(model_path))

            prediction = model.predict(patient_data)[0]

            probabilities = model.predict_proba(patient_data)[0]
            probability = float(probabilities[int(prediction)])

            st.divider()

            st.subheader("Prediction Result")

            if prediction == 0:
                st.success("Lower predicted likelihood")
                st.markdown(
                    """
                    ### No cardiovascular disease detected by the model

                    Based on the information entered, the selected
                    machine-learning model classified this record
                    as **Class 0**.
                    """
                )
            else:
                st.error("Higher predicted likelihood")
                st.markdown(
                    """
                    ### Cardiovascular disease detected by the model

                    Based on the information entered, the selected
                    machine-learning model classified this record
                    as **Class 1**.
                    """
                )

            st.markdown("### Model Probability")
            st.metric(
                label="Probability of the predicted class",
                value=f"{probability * 100:.2f}%"
            )

            st.progress(float(probability))

            st.metric(
                label="Calculated BMI",
                value=f"{bmi:.2f}"
            )

            st.info(
                "This is an experimental machine-learning prediction, "
                "not a clinical diagnosis or a validated estimate of "
                "future cardiovascular risk."
            )


# ==========================================
# 5. MODEL PERFORMANCE PAGE
# ==========================================

def performance_page():

    st.title("Model Performance Comparison")

    if RESULTS_PATH.exists():

        performance = pd.read_csv(RESULTS_PATH)

        st.subheader("Performance Metrics")

        display_data = performance.copy()

        metric_columns = [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "ROC-AUC"
        ]

        for column in metric_columns:

            display_data[column] = display_data[column].map(
                lambda value: f"{value:.2%}"
            )

        st.dataframe(
            display_data,
            width="stretch",
            hide_index=True
        )

        st.subheader("Accuracy and ROC-AUC")

        chart_data = performance.set_index("Model")[
            ["Accuracy", "ROC-AUC"]
        ] * 100

        st.bar_chart(chart_data)

        best_model = performance.loc[
            performance["ROC-AUC"].idxmax()
        ]

        st.success(
            f"Best model by ROC-AUC: {best_model['Model']} "
            f"({best_model['ROC-AUC']:.2%})"
        )

    else:

        st.error("Model comparison CSV file was not found.")

    st.divider()

    st.header("Feature Importance Analysis")

    st.write(
        """
        These charts show the features that the trained
        Random Forest and XGBoost models use most in their
        predictions.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Random Forest")

        if RF_IMPORTANCE_PATH.exists():

            st.image(
                str(RF_IMPORTANCE_PATH),
                width="stretch"
            )

        else:

            st.warning("Random Forest chart not found.")

    with col2:

        st.subheader("XGBoost")

        if XGB_IMPORTANCE_PATH.exists():

            st.image(
                str(XGB_IMPORTANCE_PATH),
                width="stretch"         
            )

        else:

            st.warning("XGBoost chart not found.")

    st.info(
        "Feature importance describes model behavior; "
        "it does not establish causation."
    )


# ==========================================
# 6. ABOUT PROJECT PAGE
# ==========================================

def about_page():

    st.title("About the Project")

    st.subheader(
        "Cardiovascular Disease Risk Prediction Using Machine Learning"
    )

    st.write(
        """
        This project is developed by the Software Engineering
        Department, Institute of Technology, Debre Markos University.
        """
    )

    st.divider()

    st.header("Project Objectives")

    st.write(
        """
        - Analyze cardiovascular disease data.
        - Prepare and preprocess the dataset.
        - Train machine learning classification algorithms.
        - Compare model performance.
        - Develop a user-friendly prediction application.
        """
    )

    st.header("Dataset Information")

    st.write("Dataset: Cardiovascular Disease Dataset")
    st.write("Original records: 70,000")
    st.write("Cleaned records: 68,612")
    st.write("Input features: 12")
    st.write("Target variable: cardio")

    st.header("Algorithms Used")

    st.write("- Logistic Regression")
    st.write("- Random Forest")
    st.write("- XGBoost")

    st.header("Technology Used")

    st.write("- Python")
    st.write("- Pandas and NumPy")
    st.write("- Scikit-learn")
    st.write("- XGBoost")
    st.write("- Streamlit")
    st.write("- Matplotlib")

    st.divider()

    st.caption(
        "Academic project. This system is not a substitute "
        "for professional medical advice."
    )


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("❤️ Cardiovascular System")

st.sidebar.write("Machine Learning Project")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Patient Prediction",
        "Model Performance",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Debre Markos University | Software Engineering"
)

# Display selected page

if page == "Home":

    home_page()

elif page == "Patient Prediction":

    prediction_page()

elif page == "Model Performance":

    performance_page()

elif page == "About Project":

    about_page()
