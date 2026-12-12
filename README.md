# How Much Do Preprocessing Choices Matter?

A controlled comparison of scaling and outlier handling across Logistic Regression, Support Vector Machine (SVM), and Random Forest using the Adult Income dataset.

## Project Overview

This project investigates how different preprocessing choices affect the performance of three machine learning models on the Adult Income dataset.

We compare three preprocessing pipelines under the same experimental setup to understand whether scaling, outlier handling, and log transformation improve classification performance.

## Research Question

How do feature scaling and outlier handling affect Logistic Regression, SVM, and Random Forest on the Adult Income dataset?

## Models

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest

## Preprocessing Pipelines

| Pipeline | Description |
|---|---|
| P1 | Median and most-frequent imputation with categorical encoding. No scaling or outlier handling. |
| P2 | P1 with StandardScaler applied to numerical features. |
| P3 | P2 with IQR-based outlier clipping and log transformation of selected numerical features. |

## Experimental Design

- Dataset: UCI Adult / Census Income Dataset
- Three machine learning models
- Three preprocessing pipelines
- Five random seeds
- 45 main experimental runs
- Stratified training, validation, and test splits
- Primary evaluation metric: Macro-F1
- Additional metrics: Accuracy and ROC-AUC

The SVM was trained on a stratified subset of 15,000 training records to manage computational cost. Logistic Regression and Random Forest used the full training data.

The test set was kept separate from the main experiments and used for final evaluation.

## Main Analysis

The project includes:

- Comparison of all models and preprocessing pipelines
- Seed-to-seed performance variation
- Paired pipeline comparisons
- Ablation study of individual preprocessing steps
- Misclassification analysis
- Subgroup performance analysis
- Training and validation performance gaps
- Final evaluation on the held-out test set

## Dataset

The project uses the Adult Income dataset from the UCI Machine Learning Repository.

The dataset contains approximately 48,842 records and 14 original input attributes. The target variable represents whether an individual's income is above or below $50,000.

The dataset is not included in this repository. Users must obtain the dataset separately and follow the preparation steps documented in the notebooks.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Jupyter Notebook / Google Colab
- Streamlit
- Git and GitHub

## Repository Structure

```text
preprocessing-impact-study/
│
├── app.py
├── project_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   └── README.md
│
├── models/
│   └── final_model.joblib
│
├── notebooks/
│   ├── 01_dataset_exploration_and_preparation.ipynb
│   ├── 02_preprocessing_pipelines.ipynb
│   ├── 03_baseline_and_models.ipynb
│   ├── 04_main_experiments.ipynb
│   ├── 05_analysis.ipynb
│   └── 06_results_and_artifacts.ipynb
│
└── results/
    ├── experiment_summary.csv
    ├── paired_comparison_summary.csv
    ├── ablation_summary.csv
    ├── error_analysis_summary.csv
    ├── subgroup_summary.csv
    ├── train_validation_gap_summary.csv
    ├── final_test_metrics.csv
    ├── final_model_comparison.csv
    ├── final_results_summary.csv
    └── [result visualizations]
```

Some files in this structure will be added as the repository is prepared for deployment.

## Running the Project

1. Clone the repository.
2. Install the required Python packages using `requirements.txt`.
3. Obtain the Adult Income dataset and follow the preparation steps in the first notebook.
4. Open the notebooks in order to reproduce the experiments.
5. Run the Streamlit application using:

```bash
streamlit run app.py
```

## Team

- Fatima Afzal
- Zainab Bilal

**Course:** CS-451 Artificial Intelligence  
**Institution:** International Islamic University Islamabad  
**Project Track:** Track A - Research and Development  
**Instructor:** Dr. Ahmad Mustafa

## Project Status

Experimental analysis and final model evaluation have been completed. Repository organization and Streamlit deployment are in progress.
