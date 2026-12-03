"""
features.py
-----------
Custom scikit-learn transformers that live INSIDE the serialized Pipeline.

Because feature engineering and range clipping are pipeline steps (not a separate
script), the exact same code runs at training time, in the FastAPI service and in the
batch CLI. There is no second implementation that can drift away from the first.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import ENGINEERED_COLS, RAW_FEATURES


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num/den, but 0 instead of inf/NaN when den == 0 (student enrolled in 0 units)."""
    num, den = num.astype(float), den.astype(float)
    out = num / den.replace(0, np.nan)
    out[(den == 0) & num.notna()] = 0.0
    return out  # stays NaN only if an input was missing -> imputed later in the pipeline


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless: adds 6 domain features to the 36 raw inputs.

    approval_rate_1st_sem / 2nd_sem : approved units / enrolled units
    overall_approval_rate           : both semesters pooled
    grade_trend                     : 2nd-sem grade - 1st-sem grade (improving or slipping?)
    eval_success_rate               : approved / evaluations sat (2nd sem)
    financial_risk_flag             : debtor OR tuition not up to date
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        missing = [c for c in RAW_FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required raw columns: {missing}")
        X = X[RAW_FEATURES].astype(float)

        X["approval_rate_1st_sem"] = _safe_ratio(
            X["curricular_units_1st_sem_approved"], X["curricular_units_1st_sem_enrolled"])
        X["approval_rate_2nd_sem"] = _safe_ratio(
            X["curricular_units_2nd_sem_approved"], X["curricular_units_2nd_sem_enrolled"])
        X["overall_approval_rate"] = _safe_ratio(
            X["curricular_units_1st_sem_approved"] + X["curricular_units_2nd_sem_approved"],
            X["curricular_units_1st_sem_enrolled"] + X["curricular_units_2nd_sem_enrolled"])
        X["grade_trend"] = X["curricular_units_2nd_sem_grade"] - X["curricular_units_1st_sem_grade"]
        X["eval_success_rate"] = _safe_ratio(
            X["curricular_units_2nd_sem_approved"], X["curricular_units_2nd_sem_evaluations"])
        fin = (X["debtor"] == 1) | (X["tuition_fees_up_to_date"] == 0)
        X["financial_risk_flag"] = fin.astype(float).where(
            X["debtor"].notna() | X["tuition_fees_up_to_date"].notna(), np.nan)
        return X[RAW_FEATURES + ENGINEERED_COLS]

    def get_feature_names_out(self, input_features=None):
        return np.array(RAW_FEATURES + ENGINEERED_COLS, dtype=object)


class ClipToTrainRange(BaseEstimator, TransformerMixin):
    """Clips numeric columns to the [min, max] seen in the TRAINING partition.

    Fitted only on train (inside the Pipeline), so an extreme value at inference time
    (e.g. 55 enrolled units) is pulled back to the training boundary instead of
    extrapolating a linear model into nonsense.
    """

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.min_ = np.nanmin(X, axis=0)
        self.max_ = np.nanmax(X, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.min_, self.max_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)
