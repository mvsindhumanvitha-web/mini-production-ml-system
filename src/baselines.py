"""
baselines.py
------------
Interpretable heuristic baseline. It is ALSO the serving fallback: if the ML model
cannot score a request, the API answers with this rule instead of failing.

Rule (what an experienced advisor would check first):
    flag the student if they passed < 50% of enrolled units across both semesters
    OR their tuition fees are not up to date.
Probabilities are the observed dropout rate of each rule group in the TRAIN split,
so the fallback still returns a calibrated-ish probability, not just 0/1.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

APPROVAL_CUTOFF = 0.5


def rule_flags(X: pd.DataFrame) -> np.ndarray:
    approved = X["curricular_units_1st_sem_approved"].astype(float) + X["curricular_units_2nd_sem_approved"].astype(float)
    enrolled = X["curricular_units_1st_sem_enrolled"].astype(float) + X["curricular_units_2nd_sem_enrolled"].astype(float)
    rate = (approved / enrolled.replace(0, np.nan)).where(enrolled != 0, 0.0)  # 0 units enrolled -> rate 0
    rate = rate.fillna(1.0)                       # unknown (missing input) -> don't flag on this criterion
    fees_late = X["tuition_fees_up_to_date"].astype(float).fillna(1) == 0
    return ((rate < APPROVAL_CUTOFF) | fees_late).to_numpy()


class HeuristicRule(BaseEstimator, ClassifierMixin):
    def fit(self, X, y):
        flags = rule_flags(X)
        y = np.asarray(y)
        self.rate_flagged_ = float(y[flags].mean())
        self.rate_not_flagged_ = float(y[~flags].mean())
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        flags = rule_flags(X)
        p = np.where(flags, self.rate_flagged_, self.rate_not_flagged_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return rule_flags(X).astype(int)
