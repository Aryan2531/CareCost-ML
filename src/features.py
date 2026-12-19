import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless domain features; lives inside every sklearn Pipeline to avoid leakage."""

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _truthy_smoker(series):
        text = series.astype("string").str.strip().str.lower()
        return text.isin(["yes", "y", "true", "1", "smoker"]) 

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        df = X.copy()

        if "age" in df.columns:
            age = pd.to_numeric(df["age"], errors="coerce")
            df["age_band"] = pd.cut(
                age, bins=[-np.inf, 25, 35, 45, 55, 65, np.inf],
                labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"],
            ).astype("object")

        if "bmi" in df.columns:
            bmi = pd.to_numeric(df["bmi"], errors="coerce")
            df["bmi_band"] = pd.cut(
                bmi, bins=[-np.inf, 18.5, 25, 30, 35, np.inf],
                labels=["underweight", "normal", "overweight", "obese_I", "obese_II_plus"],
            ).astype("object")
            if "smoker" in df.columns:
                smoker = self._truthy_smoker(df["smoker"])
                df["smoker_x_obese"] = (smoker & bmi.ge(30)).astype("int8")

        if "prior_claims" in df.columns:
            claims = pd.to_numeric(df["prior_claims"], errors="coerce").clip(lower=0)
            df["log_prior_claims"] = np.log1p(claims)

        if "exercise_days_wk" in df.columns:
            exercise = pd.to_numeric(df["exercise_days_wk"], errors="coerce")
            df["exercise_band"] = pd.cut(
                exercise, bins=[-np.inf, 0, 2, 5, np.inf],
                labels=["none", "low", "moderate", "high"],
            ).astype("object")

        if "chronic_conditions" in df.columns:
            chronic = pd.to_numeric(df["chronic_conditions"], errors="coerce")
            df["multiple_chronic_conditions"] = chronic.ge(2).astype("int8")

        return df
