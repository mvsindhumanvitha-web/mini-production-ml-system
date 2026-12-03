"""
train.py
--------
Baselines + candidate models, hyper-parameter tuning, model selection, cost-based
threshold selection and artifact export.

Run:  python -m src.train          (after python -m src.data_pipeline)

Leakage rules enforced here
  * every transformer is a step of one sklearn Pipeline -> fitted on TRAIN only
  * hyper-parameters tuned with 5-fold stratified CV *inside* TRAIN
  * model choice + decision threshold picked on out-of-fold TRAIN predictions + VALIDATION
    (each OOF prediction comes from a fold model that never saw that row)
  * TEST is not read by this script at all (evaluate.py uses it once)
"""
import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.baselines import HeuristicRule
from src.config import (ARTIFACT_DIR, BINARY_COLS, CATEGORICAL_COLS, COST_FN, COST_FP, ENGINEERED_COLS,
                        METADATA_PATH, MODEL_PATH, MODEL_RELEASE, NUMERIC_COLS, RANDOM_STATE, RAW_DATA, RAW_FEATURES,
                        REFERENCE_PROFILE_PATH, REPORT_DIR, SPLIT_DIR, TARGET_COL)
from src.data_pipeline import file_sha256
from src.features import ClipToTrainRange, FeatureEngineer
from src.monitoring.drift import build_reference_profile

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("clip", ClipToTrainRange()),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                     min_frequency=20, sparse_output=False))])
    binary = SimpleImputer(strategy="most_frequent")
    return ColumnTransformer([("num", numeric, NUMERIC_COLS + ENGINEERED_COLS),
                              ("cat", categorical, CATEGORICAL_COLS),
                              ("bin", binary, BINARY_COLS)])


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("features", FeatureEngineer()),
                     ("preprocess", build_preprocessor()),
                     ("model", estimator)])


def cost_curve(y, p, thresholds):
    out = []
    for t in thresholds:
        pred = (p >= t).astype(int)
        fn = int(((pred == 0) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        out.append({"threshold": round(float(t), 2), "fn": fn, "fp": fp,
                    "cost": COST_FN * fn + COST_FP * fp,
                    "recall": recall_score(y, pred, zero_division=0),
                    "precision": precision_score(y, pred, zero_division=0)})
    return out


def val_metrics(y, p, thr=0.5) -> dict:
    pred = (p >= thr).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1_macro": f1_score(y, pred, average="macro"), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0)}


def main():
    t0 = time.time()
    train = pd.read_csv(SPLIT_DIR / "train.csv")
    val = pd.read_csv(SPLIT_DIR / "val.csv")
    Xtr, ytr = train[RAW_FEATURES], train[TARGET_COL].to_numpy()
    Xva, yva = val[RAW_FEATURES], val[TARGET_COL].to_numpy()
    pos_weight = float((ytr == 0).sum() / (ytr == 1).sum())
    log.info("Train %d rows (dropout rate %.3f) | Val %d rows | neg/pos = %.2f",
             len(train), ytr.mean(), len(val), pos_weight)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    candidates = {}
    # ---- Baselines ----
    candidates["B0_dummy_prior"] = build_pipeline(DummyClassifier(strategy="prior")).fit(Xtr, ytr)
    candidates["B1_heuristic_rule"] = HeuristicRule().fit(Xtr, ytr)
    lr = GridSearchCV(build_pipeline(LogisticRegression(class_weight="balanced", max_iter=3000)),
                      {"model__C": [0.01, 0.1, 1.0, 10.0]}, scoring="average_precision", cv=cv, n_jobs=-1)
    candidates["B2_logreg_balanced"] = lr.fit(Xtr, ytr).best_estimator_
    log.info("LogReg best C=%s (CV PR-AUC %.4f)", lr.best_params_["model__C"], lr.best_score_)

    # ---- ML candidates ----
    rf = GridSearchCV(build_pipeline(RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample",
                                                            random_state=RANDOM_STATE, n_jobs=-1)),
                      {"model__min_samples_leaf": [1, 3, 5, 10], "model__max_features": ["sqrt", 0.3]},
                      scoring="average_precision", cv=cv, n_jobs=1)
    candidates["M1_random_forest_balanced"] = rf.fit(Xtr, ytr).best_estimator_
    log.info("RF best %s (CV PR-AUC %.4f)", rf.best_params_, rf.best_score_)

    lgb_space = {"model__n_estimators": [200, 300, 500, 800],
                 "model__learning_rate": [0.01, 0.02, 0.05, 0.1],
                 "model__num_leaves": [7, 15, 31],
                 "model__min_child_samples": [10, 20, 40],
                 "model__subsample": [0.7, 0.85, 1.0], "model__subsample_freq": [1],
                 "model__colsample_bytree": [0.5, 0.7, 1.0],
                 "model__reg_lambda": [0.0, 1.0, 5.0]}
    lgb = RandomizedSearchCV(
        build_pipeline(LGBMClassifier(scale_pos_weight=pos_weight, random_state=RANDOM_STATE,
                                      verbosity=-1, n_jobs=1)),
        lgb_space, n_iter=30, scoring="average_precision", cv=cv, random_state=RANDOM_STATE, n_jobs=-1)
    candidates["M2_lightgbm_weighted"] = lgb.fit(Xtr, ytr).best_estimator_
    best_lgb = {k.replace("model__", ""): v for k, v in lgb.best_params_.items()}
    log.info("LightGBM best %s (CV PR-AUC %.4f)", best_lgb, lgb.best_score_)

    # Second imbalance strategy: identical LightGBM with an UNWEIGHTED loss; the class skew
    # is then handled only by the cost-based decision threshold chosen below.
    candidates["M3_lightgbm_unweighted"] = build_pipeline(
        LGBMClassifier(**best_lgb, random_state=RANDOM_STATE, verbosity=-1, n_jobs=1)).fit(Xtr, ytr)

    # ---- selection: pooled out-of-fold (train, 5-fold) + validation predictions ----
    # 664 validation rows alone gave a noisy threshold, so every candidate is judged on
    # 3,760 out-of-sample predictions: 5-fold OOF on train + the untouched validation set.
    results, val_scores, oof_scores, thresholds = {}, {}, {}, {}
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    y_pool = np.r_[ytr, yva]
    for name, model in candidates.items():
        p_va = model.predict_proba(Xva)[:, 1]
        val_scores[name] = p_va
        if name.startswith(("B2", "M")):
            p_oof = cross_val_predict(clone(model), Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        else:  # dummy / rule have no tunable capacity: in-sample train scores are fine
            p_oof = model.predict_proba(Xtr)[:, 1]
        oof_scores[name] = p_oof
        p_pool = np.r_[p_oof, p_va]
        curve = cost_curve(y_pool, p_pool, grid)
        opt = min(curve, key=lambda r: (r["cost"], -r["threshold"]))
        thresholds[name] = opt["threshold"]
        results[name] = {"oof_pr_auc": round(float(average_precision_score(ytr, p_oof)), 4),
                         "val_pr_auc": round(float(average_precision_score(yva, p_va)), 4),
                         "val_roc_auc": round(float(roc_auc_score(yva, p_va)), 4),
                         "pooled_cost_opt_threshold": opt["threshold"],
                         "val_at_0.5": {k: round(float(v), 4) for k, v in val_metrics(yva, p_va, 0.5).items()},
                         "val_at_opt": {k: round(float(v), 4) for k, v in val_metrics(yva, p_va, opt["threshold"]).items()}}
        log.info("%-28s OOF PR-AUC %.4f | val PR-AUC %.4f | cost-opt t=%.2f", name,
                 results[name]["oof_pr_auc"], results[name]["val_pr_auc"], opt["threshold"])

    # Selection rule: highest mean(OOF PR-AUC, validation PR-AUC); candidates within 0.005 of the
    # top are treated as tied and the tie is broken by validation Brier score (better-calibrated
    # scores are more meaningful to advisors who read the probability).
    eligible = [n for n in results if n.startswith(("B2", "M"))]
    for n in eligible:
        results[n]["mean_pr_auc"] = round((results[n]["oof_pr_auc"] + results[n]["val_pr_auc"]) / 2, 4)
        results[n]["val_brier"] = round(float(brier_score_loss(yva, val_scores[n])), 4)
    top = max(results[n]["mean_pr_auc"] for n in eligible)
    tied = [n for n in eligible if top - results[n]["mean_pr_auc"] < 0.005]
    best_name = min(tied, key=lambda n: results[n]["val_brier"])
    best = candidates[best_name]
    log.info("Tied within 0.005 PR-AUC: %s -> selected %s (lowest Brier)", tied, best_name)

    # ---- cost-based decision threshold for the selected model ----
    curve = cost_curve(y_pool, np.r_[oof_scores[best_name], val_scores[best_name]], grid)
    opt = min(curve, key=lambda r: (r["cost"], -r["threshold"]))
    threshold = opt["threshold"]
    at05 = next(r for r in curve if r["threshold"] == 0.5)
    pd.DataFrame({"y": y_pool, "p": np.r_[oof_scores[best_name], val_scores[best_name]],
                  "source": ["train_oof"] * len(ytr) + ["val"] * len(yva)}).to_csv(
        REPORT_DIR / "pooled_scores_selected.csv", index=False)  # reused by evaluate.py sensitivity
    log.info("Cost-optimal threshold %.2f (FN=%d, FP=%d, cost=%.0f; cost@0.5=%.0f) on %d pooled rows",
             threshold, opt["fn"], opt["fp"], opt["cost"], at05["cost"], len(y_pool))

    # ---- export artifacts ----
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    data_sha = file_sha256(RAW_DATA)
    version = f"dropout-{best_name.split('_', 1)[1].replace('_', '-')}-v{MODEL_RELEASE}+data.{data_sha[:8]}"
    heur = candidates["B1_heuristic_rule"]
    metadata = {
        "model_version": version, "model_name": best_name,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "decision_threshold": threshold,
        "cost_assumption": {"cost_fn": COST_FN, "cost_fp": COST_FP},
        "raw_features": RAW_FEATURES, "engineered_features": ENGINEERED_COLS,
        "train_rows": int(len(train)), "train_dropout_rate": round(float(ytr.mean()), 4),
        "validation_metrics_at_threshold": {k: round(float(v), 4) for k, v in
                                            val_metrics(yva, val_scores[best_name], threshold).items()},
        "comparison_thresholds": thresholds,
        "fallback": {"rule": "overall approval rate < 0.5 OR tuition not up to date",
                     "p_flagged": round(heur.rate_flagged_, 4), "p_not_flagged": round(heur.rate_not_flagged_, 4),
                     "prior": round(float(ytr.mean()), 4)},
        "feature_ranges": {c: [float(Xtr[c].min()), float(Xtr[c].max())] for c in NUMERIC_COLS},
        "known_categories": {c: sorted(int(v) for v in Xtr[c].unique()) for c in CATEGORICAL_COLS},
        "training_data_sha256": data_sha,
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "lightgbm": lightgbm.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    json.dump(metadata, open(METADATA_PATH, "w"), indent=2)
    profile = build_reference_profile(Xtr.copy(), val_scores[best_name])
    json.dump(profile, open(REFERENCE_PROFILE_PATH, "w"), indent=2)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    selection = {"candidates": results, "selected": best_name,
                 "selection_rule": "max mean(OOF PR-AUC, val PR-AUC); ties (<0.005) broken by lowest val Brier",
                 "cv_best": {"logreg": {"params": lr.best_params_, "cv_pr_auc": round(lr.best_score_, 4)},
                             "random_forest": {"params": rf.best_params_, "cv_pr_auc": round(rf.best_score_, 4)},
                             "lightgbm": {"params": best_lgb, "cv_pr_auc": round(lgb.best_score_, 4)}},
                 "scale_pos_weight": round(pos_weight, 3),
                 "threshold": {"chosen": threshold, "pooled_rows": int(len(y_pool)), "at_opt": opt, "at_0.5": at05},
                 "threshold_curve": curve, "train_seconds": round(time.time() - t0, 1)}
    json.dump(selection, open(REPORT_DIR / "model_selection.json", "w"), indent=2, default=float)
    # keep the fitted comparison models so evaluate.py can score them on test once
    joblib.dump({k: v for k, v in candidates.items() if k != best_name}, ARTIFACT_DIR / "comparison_models.joblib")
    log.info("Saved %s, metadata, reference profile. Total %.1fs", MODEL_PATH.name, time.time() - t0)


if __name__ == "__main__":
    main()
