# How Much Do Preprocessing Choices Matter?

A controlled comparison of feature scaling and outlier handling across Logistic Regression, Support Vector Machine (SVM), and Random Forest on the Adult Income dataset.

## Project Overview

This project investigates how different preprocessing choices affect the performance of machine learning models on the Adult Income dataset.

We compare three machine learning algorithms under three preprocessing pipelines to examine whether scaling and outlier handling improve model performance and whether their effects differ across algorithms.

## Research Question

How do feature scaling and outlier handling affect the performance of Logistic Regression, SVM, and Random Forest on the Adult Income dataset?

## Models

- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest

## Preprocessing Pipelines

| Pipeline | Description |
|---|---|
| P1: Minimal | Imputation and one-hot encoding |
| P2: Scaling | P1 + StandardScaler |
| P3: Full preprocessing | P2 + IQR outlier clipping and log transformation of skewed numerical features |

## Experimental Design

- 3 machine learning models
- 3 preprocessing pipelines
- 5 random seeds
- 45 experimental runs
- Stratified train, validation, and test splits
- Macro-F1 as the primary evaluation metric

Additional evaluation includes accuracy, ROC-AUC, confusion matrices, ablation analysis, error analysis, and group-based performance evaluation.

## Dataset

**Adult Income Dataset (UCI Machine Learning Repository)**

The dataset contains demographic and employment-related attributes used to predict whether an individual's annual income exceeds $50,000.

The dataset will be downloaded using a Python script. Raw dataset files will not be committed to this repository.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib / Seaborn
- Jupyter Notebook
- Streamlit
- GitHub

## Project Structure

```text
preprocessing-impact-study/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
├── models/
├── results/
├── app/
├── reports/
├── requirements.txt
├── README.md
└── .gitignore
```

## Running the Project

Setup and execution instructions will be added as the implementation progresses.

## Team

- Fatima Afzal
- Zainab Bilal

**Course:** CS-451 Artificial Intelligence  
**Instructor:** Dr. Ahmad Mustafa  
**Project Track:** Research and Development (Track A)

## Project Status

Currently under development.
