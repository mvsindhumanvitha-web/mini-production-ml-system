import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH, NUMERIC_COLS, RAW_FEATURES, RAW_TARGET_COL, SPLIT_DIR, TARGET_COL
from src.features import ClipToTrainRange, FeatureEngineer


def test_splits_are_disjoint_and_stratified(record):
    tr, va, te = (pd.read_csv(SPLIT_DIR / f"{n}.csv") for n in ("train", "val", "test"))
    assert not (set(tr.student_id) & set(va.student_id) or set(tr.student_id) & set(te.student_id))
    rates = [d[TARGET_COL].mean() for d in (tr, va, te)]
    assert max(rates) - min(rates) < 0.01
    assert set(tr[RAW_TARGET_COL]) == {"Dropout", "Enrolled", "Graduate"}


def test_preprocessing_fitted_on_train_only(record):
    """Imputer medians inside the serialized pipeline must equal TRAIN medians (not train+val/test)."""
    model = joblib.load(MODEL_PATH)
    tr = pd.read_csv(SPLIT_DIR / "train.csv")
    feats = FeatureEngineer().transform(tr[RAW_FEATURES])
    imputer = model.named_steps["preprocess"].named_transformers_["num"].named_steps["impute"]
    expected = feats[NUMERIC_COLS].median().to_numpy()
    assert np.allclose(imputer.statistics_[: len(NUMERIC_COLS)], expected)
    full = pd.concat([tr, pd.read_csv(SPLIT_DIR / "test.csv")])
    clip = model.named_steps["preprocess"].named_transformers_["num"].named_steps["clip"]
    assert clip.max_[NUMERIC_COLS.index("age_at_enrollment")] == tr["age_at_enrollment"].max() <= full["age_at_enrollment"].max()


def test_feature_engineering_handles_zero_division():
    row = {c: 0 for c in RAW_FEATURES}
    out = FeatureEngineer().transform(pd.DataFrame([row]))
    assert out["approval_rate_1st_sem"].iloc[0] == 0.0
    assert np.isfinite(out.select_dtypes("number").to_numpy()).all()


def test_clipper_bounds_extremes():
    c = ClipToTrainRange().fit(np.array([[0.0], [10.0]]))
    assert c.transform(np.array([[99.0], [-5.0]])).ravel().tolist() == [10.0, 0.0]
