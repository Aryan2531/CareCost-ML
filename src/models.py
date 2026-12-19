import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostClassifier, AdaBoostRegressor, BaggingClassifier, BaggingRegressor,
    RandomForestClassifier, RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:
    from xgboost import XGBClassifier, XGBRegressor
except Exception:
    XGBClassifier = XGBRegressor = None

from .config import RANDOM_STATE
from .pipeline import make_pipeline


def regression_models(baseline_only=False):
    """Return the regression model ladder used by the isolated CV worker.

    Keep this registry as the single source of candidate estimators; final model
    promotion is performed by src.training after cross-validation.
    """
    models = {
        "Linear Regression": make_pipeline(LinearRegression()),
    }
    if baseline_only:
        return models

    models.update({
        "Linear Regression (log target)": make_pipeline(TransformedTargetRegressor(
            regressor=LinearRegression(), func=np.log1p, inverse_func=np.expm1, check_inverse=False,
        )),
        "Polynomial Ridge (degree 2)": make_pipeline(Ridge(alpha=8.0), polynomial=True),
        "Ridge": make_pipeline(Ridge(alpha=10.0)),
        "Ridge (log target)": make_pipeline(TransformedTargetRegressor(
            regressor=Ridge(alpha=8.0), func=np.log1p, inverse_func=np.expm1, check_inverse=False,
        )),
        "Lasso": make_pipeline(Lasso(alpha=0.001, max_iter=12000, random_state=RANDOM_STATE)),
        "Elastic Net": make_pipeline(ElasticNet(alpha=0.002, l1_ratio=0.35, max_iter=12000, random_state=RANDOM_STATE)),
        "Decision Tree": make_pipeline(DecisionTreeRegressor(
            max_depth=8, min_samples_leaf=8, random_state=RANDOM_STATE,
        )),
        "Bagging": make_pipeline(BaggingRegressor(
            estimator=DecisionTreeRegressor(min_samples_leaf=5, random_state=RANDOM_STATE),
            n_estimators=70, max_samples=0.85, max_features=0.9,
            bootstrap=True, oob_score=True, n_jobs=1, random_state=RANDOM_STATE,
        )),
        "Random Forest": make_pipeline(RandomForestRegressor(
            n_estimators=140, max_depth=None, min_samples_leaf=3,
            max_features=0.9, bootstrap=True, oob_score=True,
            n_jobs=1, random_state=RANDOM_STATE,
        )),
        "AdaBoost": make_pipeline(AdaBoostRegressor(
            n_estimators=100, learning_rate=0.04, loss="linear", random_state=RANDOM_STATE,
        )),
        "ANN - MLP": make_pipeline(MLPRegressor(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=0.001, learning_rate_init=0.001, batch_size=64,
            max_iter=220, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=RANDOM_STATE,
        )),
    })
    if XGBRegressor is not None:
        models["XGBoost"] = make_pipeline(XGBRegressor(
            n_estimators=140, max_depth=4, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9, min_child_weight=3,
            reg_lambda=2.0, objective="reg:squarederror", eval_metric="rmse",
            tree_method="hist", n_jobs=1, random_state=RANDOM_STATE, verbosity=0,
        ))
    return models


def classification_models(y_train, baseline_only=False):
    """Return classification candidates, deriving XGBoost class weight from y_train."""
    models = {
        "Logistic Regression": make_pipeline(LogisticRegression(
            max_iter=3000, class_weight="balanced", C=1.0,
            solver="lbfgs", random_state=RANDOM_STATE,
        )),
    }
    if baseline_only:
        return models

    negative = int((y_train == 0).sum())
    positive = int((y_train == 1).sum())
    scale_pos_weight = max(1.0, negative / max(positive, 1))

    models.update({
        "Decision Tree": make_pipeline(DecisionTreeClassifier(
            max_depth=7, min_samples_leaf=12, class_weight="balanced", random_state=RANDOM_STATE,
        )),
        "Bagging": make_pipeline(BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=8, class_weight="balanced", random_state=RANDOM_STATE),
            n_estimators=70, max_samples=0.85, max_features=0.9,
            bootstrap=True, oob_score=True, n_jobs=1, random_state=RANDOM_STATE,
        )),
        "Random Forest": make_pipeline(RandomForestClassifier(
            n_estimators=140, max_depth=None, min_samples_leaf=5,
            max_features=0.9, class_weight="balanced_subsample",
            bootstrap=True, oob_score=True, n_jobs=1, random_state=RANDOM_STATE,
        )),
        "AdaBoost": make_pipeline(AdaBoostClassifier(
            n_estimators=100, learning_rate=0.04,
            random_state=RANDOM_STATE,
        )),
        "ANN - MLP": make_pipeline(MLPClassifier(
            hidden_layer_sizes=(64, 32), activation="relu", solver="adam",
            alpha=0.001, learning_rate_init=0.001, batch_size=64,
            max_iter=220, early_stopping=True, validation_fraction=0.15,
            n_iter_no_change=20, random_state=RANDOM_STATE,
        )),
    })
    if XGBClassifier is not None:
        models["XGBoost"] = make_pipeline(XGBClassifier(
            n_estimators=140, max_depth=4, learning_rate=0.04,
            subsample=0.9, colsample_bytree=0.9, min_child_weight=3,
            reg_lambda=2.0, scale_pos_weight=scale_pos_weight,
            objective="binary:logistic", eval_metric="auc", tree_method="hist",
            n_jobs=1, random_state=RANDOM_STATE, verbosity=0,
        ))
    return models
