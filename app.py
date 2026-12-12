
import os
import shutil
import tempfile
import urllib.request

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Preprocessing Impact Study",
    page_icon="📊",
    layout="wide"
)

MODEL_URL = (
    "https://github.com/fatimaafzal33105-create/"
    "preprocessing-impact-study/releases/download/"
    "v1.0/final_model.joblib"
)

RESULTS_DIR = os.path.join(
    os.path.dirname(__file__),
    "results"
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading the trained model...")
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


# --------------------------------------------------
# RESULTS LOADING
# --------------------------------------------------

@st.cache_data
def load_result(filename, multi_header=False):

    path = os.path.join(RESULTS_DIR, filename)

    if not os.path.exists(path):
        return None

    if multi_header:
        df = pd.read_csv(path, header=[0, 1])

        df.columns = [
            " - ".join(
                str(part)
                for part in col
                if not str(part).startswith("Unnamed")
            ).strip(" -")
            for col in df.columns
        ]

        return df

    return pd.read_csv(path)


def show_result(filename, multi_header=False):

    df = load_result(filename, multi_header)

    if df is None:
        st.warning(f"{filename} was not found in the results folder.")
        return None

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    return df


def find_metric_column(df, keyword):

    matches = [
        col for col in df.columns
        if keyword.lower() in str(col).lower()
        and "mean" in str(col).lower()
    ]

    if matches:
        return matches[0]

    return None


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("How Much Do Preprocessing Choices Matter?")

st.markdown(
    """
    ### A Controlled Comparison of Scaling and Outlier Handling

    This project evaluates the impact of preprocessing choices on
    Logistic Regression, Support Vector Machine (SVM), and
    Random Forest using the Adult Income dataset.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Project Information")

st.sidebar.markdown(
    """
    **Course:** CS-451 Artificial Intelligence

    **Institution:** International Islamic University Islamabad

    **Team Members:**
    - Fatima Afzal
    - Zainab Bilal

    **Project Track:** Track A - Research and Development
    """
)

st.sidebar.divider()

st.sidebar.markdown(
    """
    **Models**
    - Logistic Regression
    - SVM
    - Random Forest

    **Pipelines**
    - P1: Imputation and encoding
    - P2: P1 + scaling
    - P3: P2 + IQR clipping and log transformation

    **Experimental runs:** 45
    **Random seeds:** 5
    """
)


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

tabs = st.tabs([
    "Overview",
    "Model Comparison",
    "Ablation Study",
    "Subgroup Analysis",
    "Error Analysis",
    "Income Prediction"
])


# --------------------------------------------------
# TAB 1: OVERVIEW
# --------------------------------------------------

with tabs[0]:

    st.header("Project Overview")

    st.write(
        """
        The purpose of this experiment is to investigate whether
        scaling and outlier handling affect the performance of
        different machine learning models.

        Three preprocessing pipelines were evaluated across
        three models and five random seeds.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Evaluated", "3")
    col2.metric("Preprocessing Pipelines", "3")
    col3.metric("Main Experimental Runs", "45")

    st.subheader("Research Question")

    st.info(
        "How do feature scaling and outlier handling affect "
        "Logistic Regression, SVM, and Random Forest on the "
        "Adult Income dataset?"
    )

    st.subheader("Preprocessing Pipelines")

    pipeline_data = pd.DataFrame({
        "Pipeline": ["P1", "P2", "P3"],
        "Description": [
            "Imputation and categorical encoding",
            "P1 with StandardScaler",
            "P2 with IQR clipping and log transformation"
        ]
    })

    st.dataframe(
        pipeline_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Final Test Results")

    show_result("final_test_metrics.csv")

    st.subheader("Overall Findings")

    show_result("final_results_summary.csv")


# --------------------------------------------------
# TAB 2: MODEL COMPARISON
# --------------------------------------------------

with tabs[1]:

    st.header("Model and Pipeline Comparison")

    st.write(
        """
        Compare the validation performance of all three models
        across P1, P2, and P3.
        """
    )

    comparison = show_result("experiment_summary.csv")

    if comparison is not None:

        metric_column = find_metric_column(
            comparison,
            "Macro-F1"
        )

        if metric_column:

            st.subheader("Validation Macro-F1 Comparison")

            chart_data = comparison.copy()

            if {"Model", "Pipeline"}.issubset(chart_data.columns):

                chart_data["Configuration"] = (
                    chart_data["Model"].astype(str)
                    + " | "
                    + chart_data["Pipeline"].astype(str)
                )

                chart_data = chart_data.set_index("Configuration")

                st.bar_chart(chart_data[metric_column])

    st.subheader("Paired Pipeline Comparisons")

    show_result("paired_comparison_summary.csv")

    st.subheader("Final Model Comparison")

    show_result("final_model_comparison.csv")


# --------------------------------------------------
# TAB 3: ABLATION STUDY
# --------------------------------------------------

with tabs[2]:

    st.header("Ablation Study")

    st.write(
        """
        The ablation study investigates the contribution of
        individual preprocessing steps by removing scaling,
        IQR clipping, or log transformation from P3.
        """
    )

    ablation = show_result("ablation_summary.csv")

    if ablation is not None:

        metric_column = find_metric_column(
            ablation,
            "Macro-F1"
        )

        if metric_column:

            st.subheader("Ablation Macro-F1 Comparison")

            chart_data = ablation.copy()

            label_columns = [
                col for col in ["Model", "Configuration"]
                if col in chart_data.columns
            ]

            if label_columns:

                chart_data["Configuration Label"] = (
                    chart_data[label_columns]
                    .astype(str)
                    .agg(" | ".join, axis=1)
                )

                chart_data = chart_data.set_index(
                    "Configuration Label"
                )

                st.bar_chart(chart_data[metric_column])

    st.subheader("Ablation Findings")

    st.markdown(
        """
        - Removing scaling strongly affects SVM performance.
        - Removing log transformation improved Macro-F1 compared
          with the complete P3 pipeline.
        - IQR clipping produced relatively small changes.
        """
    )


# --------------------------------------------------
# TAB 4: SUBGROUP ANALYSIS
# --------------------------------------------------

with tabs[3]:

    st.header("Responsible AI: Subgroup Analysis")

    st.write(
        """
        This analysis examines model performance across
        demographic subgroups using Logistic Regression and P2.
        Sex and race were excluded from model inputs but retained
        for subgroup evaluation.
        """
    )

    subgroup = show_result(
        "subgroup_summary.csv",
        multi_header=True
    )

    st.info(
        """
        Differences in subgroup performance describe the
        observed results on this dataset. They do not establish
        causation or prove discrimination.
        """
    )


# --------------------------------------------------
# TAB 5: ERROR ANALYSIS
# --------------------------------------------------

with tabs[4]:

    st.header("Error Analysis")

    st.write(
        """
        Misclassification analysis was performed using
        Logistic Regression with P2 on seed 0.
        """
    )

    show_result("error_analysis_summary.csv")

    st.subheader("Training and Validation Performance Gaps")

    show_result(
        "train_validation_gap_summary.csv",
        multi_header=True
    )

    st.subheader("Final Test Confusion Matrix")

    show_result("final_test_confusion_matrix.csv")


# --------------------------------------------------
# TAB 6: INCOME PREDICTION
# --------------------------------------------------

with tabs[5]:

    st.header("Income Prediction")

    st.write(
        """
        Enter the requested attributes to obtain a prediction
        from the trained Random Forest model.

        The model includes its own P1 preprocessing pipeline.
        """
    )

    st.warning(
        """
        This is an educational machine learning demonstration.
        Predictions are estimates from the Adult Income dataset
        and should not be treated as actual income assessments.
        """
    )

    # Load the actual trained model
    try:
        model = load_model()

        st.success("Trained Random Forest model loaded successfully.")

    except Exception as error:

        model = None

        st.error(
            "Unable to load the trained model. "
            "Please try again later."
        )

        st.caption(str(error))

    # Categorical values from the Adult Income dataset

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

    with st.form("prediction_form"):

        st.subheader("Personal and Work Details")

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
                education_options
            )

            education_num = st.number_input(
                "Education Number",
                min_value=1,
                max_value=16,
                value=13,
                help="Use the number corresponding to the selected education level."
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

    if submitted and model is not None:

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

            high_income_probability = probabilities[positive_index]

            low_income_probability = 1 - high_income_probability

            st.divider()

            st.subheader("Prediction Result")

            if prediction == 1:

                st.success("Predicted Income Category: >50K")

            else:

                st.info("Predicted Income Category: <=50K")

            col1, col2 = st.columns(2)

            col1.metric(
                "Probability of <=50K",
                f"{low_income_probability * 100:.2f}%"
            )

            col2.metric(
                "Probability of >50K",
                f"{high_income_probability * 100:.2f}%"
            )

            st.caption(
                "Probabilities are model outputs, not calibrated "
                "guarantees of an individual's actual income."
            )

        except Exception as error:

            st.error("Prediction could not be completed.")

            st.caption(str(error))


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "CS-451 Artificial Intelligence | "
    "International Islamic University Islamabad | "
    "Fatima Afzal and Zainab Bilal"
)

