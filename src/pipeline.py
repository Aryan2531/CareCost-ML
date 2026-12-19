from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures

from .features import FeatureEngineer


def make_preprocessor():
    """Build preprocessing that is fitted only on each training fold.

    Numeric and categorical columns are selected by dtype after FeatureEngineer
    runs. Unknown categories at inference time are ignored safely.
    """
    # Dense output keeps MLP support straightforward; this dataset has few columns.
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric, make_column_selector(dtype_include="number")),
            ("cat", categorical, make_column_selector(dtype_exclude="number")),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
        sparse_threshold=0.0,
    )


def make_pipeline(estimator, polynomial=False):
    """Compose feature engineering, preprocessing and an estimator in one Pipeline.

    Use this factory for every candidate so CV folds cannot share fitted
    imputers, scalers or encoders. Set polynomial=True only for polynomial models.
    """
    steps = [
        ("features", FeatureEngineer()),
        ("preprocess", make_preprocessor()),
    ]
    if polynomial:
        steps.append(("polynomial", PolynomialFeatures(degree=2, include_bias=False)))
    steps.append(("model", estimator))
    return Pipeline(steps)
