
import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer


class IQRClipper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        Q1, Q3 = np.percentile(X, [25, 75], axis=0)
        IQR = Q3 - Q1

        self.lower_bounds = Q1 - 1.5 * IQR
        self.upper_bounds = Q3 + 1.5 * IQR

        zero_iqr = IQR == 0
        self.lower_bounds[zero_iqr] = -np.inf
        self.upper_bounds[zero_iqr] = np.inf

        return self

    def transform(self, X):
        return np.clip(X, self.lower_bounds, self.upper_bounds)


def create_pipelines(numerical_features, categorical_features):

    log_features = ["fnlwgt", "capital-gain", "capital-loss"]

    log_indices = [
        numerical_features.index(feature)
        for feature in log_features
    ]

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # P1: Minimal preprocessing
    numerical_p1 = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    P1 = ColumnTransformer([
        ("numerical", numerical_p1, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # P2: Minimal preprocessing + scaling
    numerical_p2 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    P2 = ColumnTransformer([
        ("numerical", numerical_p2, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # P3: Scaling + IQR clipping + log transformation
    numerical_p3 = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("outlier_clipping", IQRClipper()),
        ("log_transform", ColumnTransformer([
            ("log", FunctionTransformer(
                np.log1p,
                feature_names_out="one-to-one"
            ), log_indices)
        ], remainder="passthrough")),
        ("scaler", StandardScaler())
    ])

    P3 = ColumnTransformer([
        ("numerical", numerical_p3, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    return {
        "P1": P1,
        "P2": P2,
        "P3": P3
    }

def create_models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier

    return {
        "Logistic Regression": LogisticRegression(
            solver="newton-cholesky",
            max_iter=1000,
            random_state=42
        ),
        "SVM": SVC(
            probability=True,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    }
