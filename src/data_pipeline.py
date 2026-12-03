"""
data_pipeline.py
----------------
Ingestion -> cleaning -> validation -> leak-free stratified split -> leakage audit.

Run:  python -m src.data_pipeline

Outputs
  data/splits/{train,val,test}.csv      partitions with student_id + labels
  data/inference/unseen_students.csv    test partition WITHOUT labels (for batch scoring demo)
  reports/split_manifest.json           sizes, class balance, data hash
  reports/leakage_audit.json            automated leakage checks
"""
import hashlib
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (BINARY_COLS, ID_COL, INFERENCE_DIR, RANDOM_STATE, RAW_DATA,
                        RAW_FEATURES, RAW_TARGET_COL, REPORT_DIR, SPLIT_DIR, TARGET_COL,
                        TEST_FRAC, VAL_FRAC)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("data_pipeline")

RENAME = {"nacionality": "nationality",
          "mother's_qualification": "mothers_qualification",
          "father's_qualification": "fathers_qualification",
          "mother's_occupation": "mothers_occupation",
          "father's_occupation": "fathers_occupation"}
VALID_TARGETS = {"Dropout", "Enrolled", "Graduate"}


def file_sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_and_clean(path=RAW_DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    log.info("Loaded %s rows x %s cols from %s", *df.shape, path.name)
    df = df.rename(columns=RENAME)
    df.columns = [c.strip().lower() for c in df.columns]

    # --- schema validation ---
    missing = [c for c in RAW_FEATURES + [RAW_TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(f"Raw file is missing columns: {missing}")
    bad_target = set(df[RAW_TARGET_COL].unique()) - VALID_TARGETS
    if bad_target:
        raise ValueError(f"Unexpected target values: {bad_target}")
    for c in BINARY_COLS:
        if not set(df[c].dropna().unique()) <= {0, 1}:
            raise ValueError(f"Binary column {c} has non 0/1 values")
    for s in ("1st", "2nd"):
        bad = (df[f"curricular_units_{s}_sem_approved"] > df[f"curricular_units_{s}_sem_enrolled"]).sum()
        if bad:
            raise ValueError(f"{bad} rows with approved > enrolled units ({s} sem)")

    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.info("Dropped %d exact duplicate rows; %d missing cells", n_before - len(df), int(df.isna().sum().sum()))

    # Stable synthetic record ID (dataset has none) -> needed for traceable batch outputs
    df.insert(0, ID_COL, [f"S{i:05d}" for i in range(len(df))])
    df[TARGET_COL] = (df[RAW_TARGET_COL] == "Dropout").astype(int)
    return df


def stratified_split(df: pd.DataFrame):
    """70/15/15, stratified on the ORIGINAL 3-class label so both the binary dropout
    rate and the share of still-enrolled students are identical in every partition."""
    train, temp = train_test_split(df, test_size=VAL_FRAC + TEST_FRAC,
                                   stratify=df[RAW_TARGET_COL], random_state=RANDOM_STATE)
    val, test = train_test_split(temp, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC),
                                 stratify=temp[RAW_TARGET_COL], random_state=RANDOM_STATE)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def leakage_audit(train, val, test) -> dict:
    audit = {}
    # 1) identical feature vectors appearing in more than one partition
    key = lambda d: pd.util.hash_pandas_object(d[RAW_FEATURES], index=False)
    ktr, kva, kte = set(key(train)), set(key(val)), set(key(test))
    audit["cross_split_duplicate_feature_rows"] = {
        "train_val": len(ktr & kva), "train_test": len(ktr & kte), "val_test": len(kva & kte)}
    # 2) disjoint IDs
    audit["id_overlap"] = len(set(train[ID_COL]) & (set(val[ID_COL]) | set(test[ID_COL])))
    # 3) no identifier / label columns among model inputs
    audit["forbidden_cols_in_features"] = [c for c in (ID_COL, RAW_TARGET_COL, TARGET_COL) if c in RAW_FEATURES]
    # 4) proxy-label scan: any single raw feature that alone predicts the label almost
    #    perfectly (AUC > 0.90) would suggest it is recorded AFTER the outcome.
    single_auc = {}
    for c in RAW_FEATURES:
        a = roc_auc_score(train[TARGET_COL], train[c])
        single_auc[c] = round(max(a, 1 - a), 4)
    top = sorted(single_auc.items(), key=lambda kv: -kv[1])[:5]
    audit["top5_single_feature_auc_train"] = dict(top)
    audit["suspicious_proxy_features"] = [c for c, a in single_auc.items() if a > 0.90]
    # 5) fit-on-train-only is enforced structurally: every transformer is a Pipeline step
    #    fitted inside train.py on the train partition only (unit-tested in tests/test_pipeline.py)
    audit["preprocessing_fit_scope"] = "train partition only (sklearn Pipeline; verified by tests/test_pipeline.py)"
    audit["threshold_and_model_selection_scope"] = "validation partition only; test used once in evaluate.py"
    audit["passed"] = (sum(audit["cross_split_duplicate_feature_rows"].values()) == 0
                       and audit["id_overlap"] == 0 and not audit["forbidden_cols_in_features"]
                       and not audit["suspicious_proxy_features"])
    return audit


def main():
    df = load_and_clean()
    train, val, test = stratified_split(df)
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    INFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("val", val), ("test", test)):
        part.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
    # "Unseen" file for the batch CLI: no labels, just ID + raw features
    test[[ID_COL] + RAW_FEATURES].to_csv(INFERENCE_DIR / "unseen_students.csv", index=False)

    manifest = {
        "source": "UCI ML Repository #697 - Predict Students' Dropout and Academic Success (CC BY 4.0)",
        "raw_sha256": file_sha256(RAW_DATA),
        "n_rows": len(df), "n_raw_features": len(RAW_FEATURES),
        "random_state": RANDOM_STATE,
        "splits": {n: {"rows": len(p), "dropout_rate": round(float(p[TARGET_COL].mean()), 4),
                       "class_counts": p[RAW_TARGET_COL].value_counts().to_dict()}
                   for n, p in (("train", train), ("val", val), ("test", test))},
    }
    audit = leakage_audit(train, val, test)
    json.dump(manifest, open(REPORT_DIR / "split_manifest.json", "w"), indent=2)
    json.dump(audit, open(REPORT_DIR / "leakage_audit.json", "w"), indent=2)
    log.info("Splits: %s", {k: v["rows"] for k, v in manifest["splits"].items()})
    log.info("Leakage audit passed: %s", audit["passed"])


if __name__ == "__main__":
    main()
