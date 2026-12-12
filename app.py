
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Preprocessing Impact Study",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

MODEL_URL = (
    "https://github.com/fatimaafzal33105-create/"
    "preprocessing-impact-study/releases/download/"
    "v1.0/final_model.joblib"
)


# =========================================================
# 2. MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading trained Random Forest model...")
def load_model():

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".joblib",
            delete=False
        ) as temp_file:

            temp_path = temp_file.name

            with urllib.request.urlopen(
                MODEL_URL,
                timeout=300
            ) as response:

                shutil.copyfileobj(response, temp_file)

        model = joblib.load(temp_path)

        return model

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


# =========================================================
# 3. SAFE CSV LOADING
# =========================================================

MULTI_HEADER_FILES = {
    "experiment_summary.csv",
    "ablation_summary.csv",
    "subgroup_summary.csv",
    "train_validation_gap_summary.csv"
}


def make_unique_columns(columns):

    cleaned = []
    counts = {}

    for index, column in enumerate(columns):

        name = str(column).strip()

        if not name or name.lower().startswith("unnamed"):
            name = f"Column_{index + 1}"

        if name in counts:
            counts[name] += 1
            name = f"{name}_{counts[name]}"
        else:
            counts[name] = 1

        cleaned.append(name)

    return cleaned


@st.cache_data
def load_result(filename):

    path = RESULTS_DIR / filename

    if not path.exists():
        return None

    try:

        if filename in MULTI_HEADER_FILES:

            df = pd.read_csv(path, header=[0, 1])

            flattened = []

            for column in df.columns:

                parts = []

                for part in column:

                    value = str(part).strip()

                    if (
                        value
                        and not value.lower().startswith("unnamed")
                    ):
                        parts.append(value)

                flattened.append(" - ".join(parts))

            df.columns = make_unique_columns(flattened)

        else:

            df = pd.read_csv(path)

            df.columns = make_unique_columns(df.columns)

        # Final safety check
        df.columns = make_unique_columns(df.columns)

        return df

    except Exception as error:

        st.warning(f"Could not read {filename}: {error}")

        return None


def show_result(filename, title=None):

    df = load_result(filename)

    if title:
        st.subheader(title)

    if df is None:

        st.info(f"{filename} is not available.")

        return None

    if df.empty:

        st.info(f"{filename} contains no data.")

        return df

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    return df


# =========================================================
# 4. CHART HELPERS
# =========================================================

def find_column(df, keyword, required_word=None):

    if df is None:
        return None

    for column in df.columns:

        name = str(column).lower()

        if keyword.lower() in name:

            if required_word is None:
                return column

            if required_word.lower() in name:
                return column

    return None


def show_comparison_chart(
    df,
    metric_keyword,
    chart_title,
    label_columns
):

    if df is None or df.empty:
        return

    metric_column = find_column(
        df,
        metric_keyword,
        "mean"
    )

    if metric_column is None:
        return

    available_labels = [
        column
        for column in label_columns
        if column in df.columns
    ]

    if not available_labels:
        return

    chart_data = df.copy()

    chart_data["Configuration"] = (
        chart_data[available_labels]
        .astype(str)
        .agg(" | ".join, axis=1)
    )

    chart_data[metric_column] = pd.to_numeric(
        chart_data[metric_column],
        errors="coerce"
    )

    chart_data = chart_data.dropna(
        subset=[metric_column]
    )

    if chart_data.empty:
        return

    chart_data = chart_data.set_index("Configuration")

    st.subheader(chart_title)

    st.bar_chart(
        chart_data[metric_column],
        use_container_width=True
    )


# =========================================================
# 5. RESULT IMAGE GALLERY
# =========================================================

def show_result_images():

    image_extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp"
    }

    if not RESULTS_DIR.exists():
        return

    image_files = sorted([
        file
        for file in RESULTS_DIR.iterdir()
        if file.is_file()
        and file.suffix.lower() in image_extensions
    ])

    if not image_files:

        st.info("No result images were found in the results folder.")

        return

    st.write(
        "The following visualizations were generated "
        "during the experimental analysis."
    )

    columns = st.columns(2)

    for index, image_file in enumerate(image_files):

        with columns[index % 2]:

            st.image(
                str(image_file),
                caption=image_file.stem.replace("_", " ").title(),
                use_container_width=True
            )


# =========================================================
# 6. SIDEBAR
# =========================================================

st.sidebar.title("📊 Project Dashboard")

st.sidebar.markdown(
    """
    **How Much Do Preprocessing Choices Matter?**

    A controlled comparison of feature scaling and
    outlier handling across machine learning models.

    ---

    **Course:** CS-451 Artificial Intelligence

    **Institution:** International Islamic University Islamabad

    **Team Members:**
    - Fatima Afzal
    - Zainab Bilal

    **Project Track:** Track A

    ---

    **Models**
    - Logistic Regression
    - Support Vector Machine
    - Random Forest

    **Preprocessing Pipelines**
    - P1: Imputation and encoding
    - P2: P1 + StandardScaler
    - P3: P2 + IQR clipping and log transformation

    **Main Experiments:** 45
    **Random Seeds:** 5
    """
)

st.sidebar.divider()

st.sidebar.caption(
    "Adult Income Dataset | UCI Machine Learning Repository"
)


# =========================================================
# 7. MAIN HEADER
# =========================================================

st.title("How Much Do Preprocessing Choices Matter?")

st.markdown(
    """
    ### A Controlled Comparison of Scaling and Outlier Handling

    This project investigates how different preprocessing
    choices affect Logistic Regression, Support Vector Machine
    (SVM), and Random Forest on the Adult Income dataset.
    """
)

st.divider()


# =========================================================
# 8. NAVIGATION
# =========================================================

page = st.sidebar.radio(
    "Navigate Dashboard",
    [
        "Project Overview",
        "Model Comparison",
        "Ablation Study",
        "Subgroup Analysis",
        "Error Analysis",
        "Result Visualizations",
        "Income Prediction"
    ]
)


# =========================================================
# PAGE 1: PROJECT OVERVIEW
# =========================================================

if page == "Project Overview":

    st.header("Project Overview")

    st.write(
        """
        The objective of this study is to examine whether
        feature scaling and outlier handling influence the
        performance of different machine learning algorithms.

        Three preprocessing pipelines were evaluated across
        three machine learning models using five random seeds.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Evaluated", "3")
    col2.metric("Preprocessing Pipelines", "3")
    col3.metric("Experimental Runs", "45")

    st.divider()

    st.subheader("Research Question")

    st.info(
        "How do feature scaling and outlier handling affect "
        "Logistic Regression, SVM, and Random Forest "
        "on the Adult Income dataset?"
    )

    st.subheader("Preprocessing Pipelines")

    pipeline_data = pd.DataFrame({
        "Pipeline": ["P1", "P2", "P3"],
        "Description": [
            "Median/mode imputation and categorical encoding",
            "P1 with StandardScaler",
            "P2 with IQR clipping and log transformation"
        ]
    })

    st.dataframe(
        pipeline_data,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.header("Final Test Performance")

    metrics = show_result("final_test_metrics.csv")

    st.subheader("Final Model Comparison")

    show_result("final_model_comparison.csv")

    st.divider()

    st.header("Main Research Findings")

    show_result("final_results_summary.csv")


# =========================================================
# PAGE 2: MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    st.header("Model and Pipeline Comparison")

    st.write(
        """
        This section compares the training and validation
        performance of all three models across P1, P2, and P3.
        Results represent the mean across five random seeds.
        """
    )

    comparison = show_result("experiment_summary.csv")

    show_comparison_chart(
        comparison,
        "Macro-F1",
        "Validation Macro-F1 Comparison",
        ["Model", "Pipeline"]
    )

    show_comparison_chart(
        comparison,
        "Validation Accuracy",
        "Validation Accuracy Comparison",
        ["Model", "Pipeline"]
    )

    show_comparison_chart(
        comparison,
        "ROC-AUC",
        "Validation ROC-AUC Comparison",
        ["Model", "Pipeline"]
    )

    st.divider()

    show_result(
        "paired_comparison_summary.csv",
        "Paired Pipeline Comparisons"
    )

    show_result(
        "final_model_comparison.csv",
        "Final Model Comparison"
    )

    st.info(
        """
        Key observation: Scaling substantially improved SVM
        performance, while Logistic Regression and Random Forest
        showed comparatively small changes.
        """
    )


# =========================================================
# PAGE 3: ABLATION STUDY
# =========================================================

elif page == "Ablation Study":

    st.header("Ablation Study")

    st.write(
        """
        The ablation study examines the contribution of
        individual preprocessing steps by removing selected
        components from the complete P3 pipeline.
        """
    )

    ablation = show_result("ablation_summary.csv")

    show_comparison_chart(
        ablation,
        "Macro-F1",
        "Ablation Validation Macro-F1",
        ["Model", "Configuration"]
    )

    show_comparison_chart(
        ablation,
        "Validation Accuracy",
        "Ablation Validation Accuracy",
        ["Model", "Configuration"]
    )

    show_comparison_chart(
        ablation,
        "ROC-AUC",
        "Ablation Validation ROC-AUC",
        ["Model", "Configuration"]
    )

    st.divider()

    show_result(
        "ablation_comparison.csv",
        "Ablation Comparison Details"
    )

    st.subheader("Interpretation")

    st.markdown(
        """
        - Removing scaling affected SVM performance.
        - Removing log transformation improved results
          compared with the complete P3 pipeline in the
          observed experiments.
        - IQR clipping produced relatively small changes.
        - The effect of preprocessing depended on the
          machine learning algorithm.
        """
    )


# =========================================================
# PAGE 4: SUBGROUP ANALYSIS
# =========================================================

elif page == "Subgroup Analysis":

    st.header("Responsible AI: Subgroup Analysis")

    st.write(
        """
        This section examines model performance across
        demographic subgroups using Logistic Regression
        with preprocessing pipeline P2.

        Sex and race were excluded from model inputs but
        retained for subgroup evaluation.
        """
    )

    subgroup = show_result("subgroup_summary.csv")

    st.divider()

    st.subheader("Subgroup Findings")

    st.markdown(
        """
        **Age Groups**

        The results show differences in performance across
        age groups. Younger groups had lower high-income recall
        than some older groups in the observed experiments.

        **Sex Groups**

        The results also show differences in accuracy,
        Macro-F1, and high-income recall between the
        evaluated groups.
        """
    )

    st.warning(
        """
        These results describe observed performance differences
        in this dataset. They do not establish causation or,
        on their own, prove discrimination.
        """
    )


# =========================================================
# PAGE 5: ERROR ANALYSIS
# =========================================================

elif page == "Error Analysis":

    st.header("Error Analysis")

    st.write(
        """
        Misclassification analysis was performed using
        Logistic Regression with P2 on seed 0.
        """
    )

    show_result(
        "error_analysis_summary.csv",
        "Error Analysis Summary"
    )

    st.divider()

    show_result(
        "misclassified_examples.csv",
        "Misclassified Examples"
    )

    st.divider()

    show_result(
        "train_validation_gap_summary.csv",
        "Training and Validation Performance Gaps"
    )

    st.divider()

    show_result(
        "final_test_confusion_matrix.csv",
        "Final Test Confusion Matrix"
    )

    st.info(
        """
        Random Forest showed a noticeably larger training-
        validation Macro-F1 gap than the other models,
        indicating a greater tendency to overfit.
        """
    )


# =========================================================
# PAGE 6: RESULT VISUALIZATIONS
# =========================================================

elif page == "Result Visualizations":

    st.header("Experimental Result Visualizations")

    st.write(
        """
        These figures were generated during the analysis
        notebooks and are displayed directly from the
        repository's results folder.
        """
    )

    show_result_images()


# =========================================================
# PAGE 7: INCOME PREDICTION
# =========================================================

elif page == "Income Prediction":

    st.header("Adult Income Prediction")

    st.write(
        """
        Enter the requested attributes to obtain a prediction
        from the trained Random Forest model.

        The saved model includes its own P1 preprocessing
        pipeline. No separate preprocessing is required.
        """
    )

    st.warning(
        """
        Educational demonstration only. Predictions are
        estimates produced from the Adult Income dataset.
        They should not be treated as actual income assessments.
        """
    )

    # Load model only when this page is opened.
    try:

        model = load_model()

        st.success(
            "Trained Random Forest model loaded successfully."
        )

    except Exception as error:

        model = None

        st.error(
            "The trained model could not be loaded."
        )

        st.caption(str(error))

    workclass_options = [
        "Private",
        "Self-emp-not-inc",
        "Self-emp-inc",
        "Federal-gov",
        "Local-gov",
        "State-gov",
        "Without-pay",
        "Never-worked"
    ]

    education_options = [
        "Bachelors",
        "Some-college",
        "11th",
        "HS-grad",
        "Prof-school",
        "Assoc-acdm",
        "Assoc-voc",
        "9th",
        "7th-8th",
        "12th",
        "Masters",
        "1st-4th",
        "10th",
        "Doctorate",
        "5th-6th",
        "Preschool"
    ]

    education_numbers = {
        "Preschool": 1,
        "1st-4th": 2,
        "5th-6th": 3,
        "7th-8th": 4,
        "9th": 5,
        "10th": 6,
        "11th": 7,
        "12th": 8,
        "HS-grad": 9,
        "Some-college": 10,
        "Assoc-voc": 11,
        "Assoc-acdm": 12,
        "Bachelors": 13,
        "Masters": 14,
        "Prof-school": 15,
        "Doctorate": 16
    }

    marital_options = [
        "Married-civ-spouse",
        "Divorced",
        "Never-married",
        "Separated",
        "Widowed",
        "Married-spouse-absent",
        "Married-AF-spouse"
    ]

    occupation_options = [
        "Tech-support",
        "Craft-repair",
        "Other-service",
        "Sales",
        "Exec-managerial",
        "Prof-specialty",
        "Handlers-cleaners",
        "Machine-op-inspct",
        "Adm-clerical",
        "Farming-fishing",
        "Transport-moving",
        "Priv-house-serv",
        "Protective-serv",
        "Armed-Forces"
    ]

    relationship_options = [
        "Wife",
        "Own-child",
        "Husband",
        "Not-in-family",
        "Other-relative",
        "Unmarried"
    ]

    country_options = [
        "United-States",
        "Cambodia",
        "England",
        "Puerto-Rico",
        "Canada",
        "Germany",
        "Outlying-US(Guam-USVI-etc)",
        "India",
        "Japan",
        "Greece",
        "South",
        "China",
        "Cuba",
        "Iran",
        "Honduras",
        "Philippines",
        "Italy",
        "Poland",
        "Jamaica",
        "Vietnam",
        "Mexico",
        "Portugal",
        "Ireland",
        "France",
        "Dominican-Republic",
        "Laos",
        "Ecuador",
        "Taiwan",
        "Haiti",
        "Columbia",
        "Hungary",
        "Guatemala",
        "Nicaragua",
        "Scotland",
        "Thailand",
        "Yugoslavia",
        "El-Salvador",
        "Trinadad&Tobago",
        "Peru",
        "Hong",
        "Holand-Netherlands"
    ]

    with st.form("income_prediction_form"):

        st.subheader("Personal and Employment Details")

        col1, col2 = st.columns(2)

        with col1:

            age = st.number_input(
                "Age",
                min_value=17,
                max_value=90,
                value=35
            )

            workclass = st.selectbox(
                "Workclass",
                workclass_options
            )

            education = st.selectbox(
                "Education",
                education_options,
                index=education_options.index("Bachelors")
            )

            education_num = education_numbers[education]

            st.caption(
                f"Education Number: {education_num}"
            )

            marital_status = st.selectbox(
                "Marital Status",
                marital_options
            )

            occupation = st.selectbox(
                "Occupation",
                occupation_options
            )

        with col2:

            relationship = st.selectbox(
                "Relationship",
                relationship_options
            )

            native_country = st.selectbox(
                "Native Country",
                country_options
            )

            fnlwgt = st.number_input(
                "Final Weight (fnlwgt)",
                min_value=10000,
                max_value=1500000,
                value=189778
            )

            capital_gain = st.number_input(
                "Capital Gain",
                min_value=0,
                max_value=99999,
                value=0
            )

            capital_loss = st.number_input(
                "Capital Loss",
                min_value=0,
                max_value=4356,
                value=0
            )

            hours_per_week = st.number_input(
                "Hours Per Week",
                min_value=1,
                max_value=99,
                value=40
            )

        submitted = st.form_submit_button(
            "Predict Income",
            type="primary",
            use_container_width=True
        )

    if submitted:

        if model is None:

            st.error(
                "Prediction is unavailable because the model "
                "could not be loaded."
            )

        else:

            input_data = pd.DataFrame([{
                "age": age,
                "fnlwgt": fnlwgt,
                "education-num": education_num,
                "capital-gain": capital_gain,
                "capital-loss": capital_loss,
                "hours-per-week": hours_per_week,
                "workclass": workclass,
                "education": education,
                "marital-status": marital_status,
                "occupation": occupation,
                "relationship": relationship,
                "native-country": native_country
            }])

            try:

                prediction = model.predict(input_data)[0]

                probabilities = model.predict_proba(input_data)[0]

                classes = list(model.classes_)

                positive_index = classes.index(1)

                high_income_probability = probabilities[
                    positive_index
                ]

                low_income_probability = (
                    1 - high_income_probability
                )

                st.divider()

                st.subheader("Prediction Result")

                if prediction == 1:

                    st.success(
                        "Predicted Income Category: >50K"
                    )

                else:

                    st.info(
                        "Predicted Income Category: <=50K"
                    )

                result_col1, result_col2 = st.columns(2)

                result_col1.metric(
                    "Probability of <=50K",
                    f"{low_income_probability * 100:.2f}%"
                )

                result_col2.metric(
                    "Probability of >50K",
                    f"{high_income_probability * 100:.2f}%"
                )

                st.caption(
                    "Probabilities are model outputs, not "
                    "guarantees of an individual's actual income."
                )

            except Exception as error:

                st.error("Prediction could not be completed.")

                st.caption(str(error))


# =========================================================
# 9. FOOTER
# =========================================================

st.divider()

st.caption(
    "CS-451 Artificial Intelligence | "
    "International Islamic University Islamabad | "
    "Fatima Afzal and Zainab Bilal"
)
