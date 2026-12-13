# How Much Do Preprocessing Choices Matter?

A controlled comparison of scaling and outlier handling across Logistic Regression, Support Vector Machine (SVM), and Random Forest using the Adult Income dataset.

## Project Overview

This project investigates how different preprocessing choices affect the performance of three machine learning models on the Adult Income dataset.

We compare three preprocessing pipelines under the same experimental setup to understand whether feature scaling, outlier handling, and log transformation improve classification performance.

**Research Question:**

How do feature scaling and outlier handling affect Logistic Regression, SVM, and Random Forest on the Adult Income dataset?

## Project Details

- **Course:** CS-451 Artificial Intelligence
- **Project Track:** Track A - Research and Development
- **Institution:** International Islamic University Islamabad
- **Instructor:** Dr. Ahmad Mustafa

## Team

- Fatima Afzal
- Zainab Bilal

## Live Demo

[Open the Streamlit Application](https://preprocessing-impact-study.streamlit.app/)

The application allows users to explore the experimental results, compare preprocessing pipelines, view analysis and visualizations, and test the final trained model using custom input values.


## Demo Video

[Watch the Project Demonstration](https://drive.google.com/file/d/1j3viON2Zbf657PRqbVFP0Tf30a5jn6X0/view?usp=sharing)

The video demonstrates the deployed Streamlit application, experimental results, visualizations, and income prediction feature.


## Models

The project evaluates three machine learning models:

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

- **Dataset:** UCI Adult / Census Income Dataset
- Three machine learning models
- Three preprocessing pipelines
- Five random seeds: 0, 1, 2, 3, and 4
- 45 main experimental runs
- Stratified training, validation, and test splits (70/15/15)
- **Primary evaluation metric:** Macro-F1
- Additional metrics: Accuracy and ROC-AUC

The SVM was trained on a stratified subset of 15,000 training records to manage computational cost. Logistic Regression and Random Forest used the full training data.

The test set was kept separate from the main experiments and used for final model evaluation.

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

## Key Findings

- Feature scaling substantially improved SVM performance.
- Logistic Regression showed little improvement from scaling.
- Random Forest was relatively insensitive to feature scaling.
- IQR clipping and log transformation did not consistently improve model performance.
- Random Forest with P1 achieved the best final test performance among the evaluated models.

### Final Test Performance

The selected final model was Random Forest with preprocessing pipeline P1.

| Metric | Result |
|---|---:|
| Accuracy | 0.8499 |
| Macro-F1 | 0.7851 |
| ROC-AUC | 0.8995 |

These results were obtained using the held-out test set.

## Limitations

- The experiments use only the Adult Income dataset, so the findings may not generalize to other datasets.
- SVM was trained on a stratified subset of 15,000 records due to computational constraints.
- The project evaluates selected preprocessing techniques and does not cover every possible scaling or outlier-handling method.
- Subgroup analysis describes model performance on this dataset and does not establish causation or discrimination.
- The final results depend on the dataset, selected models, preprocessing configurations, and experimental setup.

## Dataset

The project uses the Adult Income dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult).

The dataset contains approximately 48,842 records and 14 original input attributes. The target variable represents whether an individual's annual income is above or below $50,000.

The dataset is not included in this repository. Users must obtain it separately and follow the preparation steps documented in the first notebook.

Refer to `data/README.md` for dataset source information and licensing details.

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Seaborn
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
│   └── README.md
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
    ├── final_test_confusion_matrix.csv
    ├── final_model_comparison.csv
    ├── final_results_summary.csv
    └── result visualizations
```

The trained model is distributed separately through the GitHub Release because of its file size.

### Download the Trained Model

[Download final_model.joblib](https://github.com/fatimaafzal33105-create/preprocessing-impact-study/releases/download/v1.0/final_model.joblib)

## Setup and Installation

### 1. Clone the Repository

```bash
git clone https://github.com/fatimaafzal33105-create/preprocessing-impact-study.git
cd preprocessing-impact-study
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Project

### Run the Streamlit Application

```bash
streamlit run app.py
```

### Reproduce the Experiments

1. Obtain the Adult Income dataset from UCI.
2. Follow the data preparation instructions in the first notebook.
3. Open the notebooks in the `notebooks/` directory.
4. Run the notebooks in numerical order, from 01 to 06.
5. Review the generated experimental results and visualizations.

## AI Use Statement

AI tools were used to assist with code explanations, debugging, development support, and documentation. The team reviewed the implementation, conducted the experiments, analysed the results, and verified the final project outputs.

## Project Status

Experimental analysis, final model evaluation, and Streamlit deployment have been completed. The repository contains the project notebooks, experimental results, trained model download information, and supporting files.
