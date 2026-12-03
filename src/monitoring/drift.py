"""
drift.py
--------
Data-drift and prediction-drift monitor (PSI + two-sample Kolmogorov-Smirnov).

Reference = TRAIN partition inputs (saved at training time to artifacts/) and the
model's out-of-sample score distribution on the VALIDATION partition.

Run:  python -m src.monitoring.drift --batch data/monitoring/batch_drifted.csv --name drifted

Thresholds (industry-standard PSI bands, see report Section 4.3)
  PSI < 0.10 stable | 0.10-0.25 moderate -> WARN | >= 0.25 major -> ALERT
  KS: flagged if D >= 0.10 and p < 0.01 (continuous features only)
  Data quality: missing-rate > 5% or unseen-category rate > 2% on any feature -> ALERT (block retraining)
"""
import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import (ARTIFACT_DIR, BINARY_COLS, CATEGORICAL_COLS, METADATA_PATH, MODEL_PATH,
                        NUMERIC_COLS, RAW_FEATURES, REFERENCE_PROFILE_PATH, REPORT_DIR)

EPS = 1e-4
PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_D, KS_P = 0.10, 0.01
REFERENCE_SAMPLE_PATH = ARTIFACT_DIR / "reference_sample.csv"


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _numeric_bins(ref: pd.Series, n_bins=10):
    edges = np.unique(np.quantile(ref.dropna(), np.linspace(0, 1, n_bins + 1))[1:-1])
    return [-np.inf, *edges.tolist(), np.inf]


def _hist(values: pd.Series, edges) -> np.ndarray:
    counts, _ = np.histogram(values.dropna(), bins=edges)
    return counts / max(counts.sum(), 1)


def build_reference_profile(train_X: pd.DataFrame, val_scores: np.ndarray) -> dict:
    """Called by train.py. Stores bin edges + expected proportions for every input."""
    prof = {"numeric": {}, "categorical": {}, "score": {}}
    for c in NUMERIC_COLS:
        edges = _numeric_bins(train_X[c])
        prof["numeric"][c] = {"edges": edges, "expected": _hist(train_X[c], edges).tolist(),
                              "min": float(train_X[c].min()), "max": float(train_X[c].max())}
    for c in CATEGORICAL_COLS + BINARY_COLS:
        freq = train_X[c].value_counts(normalize=True)
        prof["categorical"][c] = {"categories": [int(k) for k in freq.index], "expected": freq.tolist()}
    s_edges = _numeric_bins(pd.Series(val_scores))
    prof["score"] = {"edges": s_edges, "expected": _hist(pd.Series(val_scores), s_edges).tolist()}
    train_X[RAW_FEATURES].to_csv(REFERENCE_SAMPLE_PATH, index=False)
    return prof


def _status(psi):
    return "ALERT" if psi >= PSI_ALERT else ("WARN" if psi >= PSI_WARN else "OK")


def check_drift(batch: pd.DataFrame, profile: dict, reference: pd.DataFrame, model=None) -> dict:
    rows = []
    for c in NUMERIC_COLS:
        p = profile["numeric"][c]
        edges = [float(x) for x in p["edges"]]
        psi = _psi(np.array(p["expected"]), _hist(batch[c], edges))
        res = ks_2samp(reference[c].dropna(), batch[c].dropna())
        continuous = reference[c].nunique() > 20
        ks_flag = bool(continuous and res.statistic >= KS_D and res.pvalue < KS_P)
        rows.append({"feature": c, "type": "numeric", "psi": round(psi, 4), "ks_d": round(float(res.statistic), 4),
                     "ks_p": float(f"{res.pvalue:.3g}"), "ks_flag": ks_flag,
                     "missing_rate": round(float(batch[c].isna().mean()), 4),
                     "out_of_range_rate": round(float(((batch[c] < p["min"]) | (batch[c] > p["max"])).mean()), 4),
                     "status": "ALERT" if (_status(psi) == "ALERT") else ("WARN" if (_status(psi) == "WARN" or ks_flag) else "OK")})
    for c in CATEGORICAL_COLS + BINARY_COLS:
        p = profile["categorical"][c]
        cats = p["categories"]
        obs = batch[c].dropna().astype(int)
        actual = np.array([(obs == k).mean() for k in cats] + [(~obs.isin(cats)).mean()])
        expected = np.array(p["expected"] + [0.0])
        psi = _psi(expected, actual)
        rows.append({"feature": c, "type": "categorical", "psi": round(psi, 4), "ks_d": None, "ks_p": None,
                     "ks_flag": False, "missing_rate": round(float(batch[c].isna().mean()), 4),
                     "unseen_category_rate": round(float(actual[-1]), 4), "status": _status(psi)})

    result = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "n_rows": int(len(batch)), "features": rows}

    if model is not None:  # prediction drift: compare score distribution to validation reference
        scores = model.predict_proba(batch[RAW_FEATURES])[:, 1]
        sp = profile["score"]
        edges = [float(x) for x in sp["edges"]]
        s_psi = _psi(np.array(sp["expected"]), _hist(pd.Series(scores), edges))
        result["prediction_drift"] = {"score_psi": round(s_psi, 4), "status": _status(s_psi),
                                      "mean_score": round(float(scores.mean()), 4),
                                      "share_flagged_high_risk": round(float((scores >= 0.6).mean()), 4)}

    n_alert = sum(r["status"] == "ALERT" for r in rows)
    n_warn = sum(r["status"] == "WARN" for r in rows)
    # data-quality = broken pipeline (missing values, codes never seen in training);
    # out-of-training-range values are reported but treated as a DRIFT signal, not a DQ fault
    dq_alert = any(r["missing_rate"] > 0.05 or (r.get("unseen_category_rate") or 0) > 0.02 for r in rows)
    pred_alert = result.get("prediction_drift", {}).get("status") == "ALERT"
    if dq_alert:
        decision = "ALERT (data quality): page data owner; do NOT retrain on this batch"
    elif n_alert or pred_alert:
        decision = "ALERT (drift): open retraining review; check labelled performance"
    elif n_warn:
        decision = "WARN: log + watch next batch"
    else:
        decision = "OK: no action"
    result["summary"] = {"features_alert": n_alert, "features_warn": n_warn,
                         "data_quality_alert": dq_alert, "decision": decision}
    return result


def main():
    ap = argparse.ArgumentParser(description="PSI/KS drift check for one scoring batch")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    profile = json.load(open(REFERENCE_PROFILE_PATH))
    reference = pd.read_csv(REFERENCE_SAMPLE_PATH)
    model = joblib.load(MODEL_PATH)
    batch = pd.read_csv(args.batch)
    res = check_drift(batch, profile, reference, model)
    res["batch_name"] = args.name
    res["model_version"] = json.load(open(METADATA_PATH))["model_version"]
    out = REPORT_DIR / f"drift_{args.name}.json"
    json.dump(res, open(out, "w"), indent=2)
    top = sorted(res["features"], key=lambda r: -r["psi"])[:6]
    print(f"[{args.name}] rows={res['n_rows']}  decision={res['summary']['decision']}")
    print(f"  prediction drift: {res.get('prediction_drift')}")
    for r in top:
        print(f"  {r['feature']:<45} PSI={r['psi']:<7} KS_D={r['ks_d']}  {r['status']}")
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
