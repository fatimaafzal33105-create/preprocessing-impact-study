
# Dataset Information

## Adult Income Dataset

This project uses the Adult Income (Census Income) dataset from the UCI Machine Learning Repository.

**Source:** https://archive.ics.uci.edu/dataset/2/adult

### Dataset Description

- Approximately 48,842 records.
- 14 original input attributes.
- Binary target variable: income (`<=50K` or `>50K`).

### Data Preparation

The dataset was prepared using the following steps:

1. Missing values represented by `?` were converted to NaN.
2. Target labels were cleaned by removing trailing periods.
3. Missing values were handled through preprocessing pipelines.
4. The target variable was converted into binary labels.
5. The dataset was divided into stratified training, validation, and test sets using five random seeds.
6. The `sex` and `race` attributes were excluded from model inputs but retained for subgroup performance analysis.

### Data Availability

The original and cleaned dataset files are not included in this repository.
### Licence and Attribution

The Adult dataset is provided by the UCI Machine Learning Repository.

**Dataset citation:**

Becker, B. and Kohavi, R. (1996). Adult. UCI Machine Learning Repository.

https://doi.org/10.24432/C5XW20

Refer to the UCI dataset page for the applicable dataset terms and usage information:

https://archive.ics.uci.edu/dataset/2/adult

This project does not claim ownership of the original dataset. The dataset is used for academic and educational purposes.
Users should download the dataset directly from the UCI Machine Learning Repository and follow the preparation steps documented in the project notebooks.

### Data Usage

The dataset is used for academic research and educational experimentation to study the effect of preprocessing choices on machine learning model performance.
