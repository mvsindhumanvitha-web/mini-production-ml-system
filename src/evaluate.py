"""
evaluate.py
-----------
One-time evaluation on the held-out TEST partition.

Run:  python -m src.evaluate      (after python -m src.train)

Produces reports/test_metrics.json and reports/figures/*.png:
  - model vs baselines (PR-AUC, ROC-AUC, F1-macro, recall, precision, business cost)
  - bootstrap 95% CIs, confusion matrix, PR curves, calibration, threshold/cost curve
  - cost-ratio sensitivity, slice (subgroup) analysis, permutation importance
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)

from src.config import (ARTIFACT_DIR, COST_FN, COST_FP, FIG_DIR, METADATA_PATH, MODEL_PATH, NEUTRAL,
                        PALETTE, RAW_FEATURES, REPORT_DIR, SPLIT_DIR, TARGET_COL)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8a8985", "figure.dpi": 150})
LABELS = {"B0_dummy_prior": "B0 Dummy (prior)", "B1_heuristic_rule": "B1 Heuristic rule",
          "B2_logreg_balanced": "B2 LogReg (balanced)", "M1_random_forest_balanced": "M1 Random Forest (balanced)",
          "M2_lightgbm_weighted": "M2 LightGBM (weighted)", "M3_lightgbm_unweighted": "M3 LightGBM (unweighted + cost threshold)"}


def opt_threshold(y, p, cfn=COST_FN, cfp=COST_FP):
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    costs = [cfn * ((p < t) & (y == 1)).sum() + cfp * ((p >= t) & (y == 0)).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])


def op_metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": t, "pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1_macro": f1_score(y, pred, average="macro"), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "brier": brier_score_loss(y, p),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "flag_rate": float(pred.mean()),
            "cost_per_100": float((COST_FN * fn + COST_FP * fp) / len(y) * 100)}


def bootstrap_ci(y, p, t, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    stats = {"pr_auc": [], "recall": [], "precision": [], "f1_macro": []}
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        yb, pb = y[b], p[b]
        if yb.min() == yb.max():
            continue
        pred = (pb >= t).astype(int)
        stats["pr_auc"].append(average_precision_score(yb, pb))
        stats["recall"].append(recall_score(yb, pred))
        stats["precision"].append(precision_score(yb, pred, zero_division=0))
        stats["f1_macro"].append(f1_score(yb, pred, average="macro"))
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in stats.items()}


def slice_table(df, y, p, t):
    age = pd.cut(df["age_at_enrollment"], [0, 20, 25, 200], labels=["<=20", "21-25", ">25"])
    groups = {"gender": df["gender"].map({0: "female", 1: "male"}),
              "scholarship_holder": df["scholarship_holder"].map({0: "no", 1: "yes"}),
              "age_at_enrollment": age.astype(str),
              "attendance": df["daytime_evening_attendance"].map({0: "evening", 1: "daytime"}),
              "debtor": df["debtor"].map({0: "no", 1: "yes"})}
    rows = []
    pred = (p >= t).astype(int)
    for g, col in groups.items():
        for level in sorted(col.unique()):
            m = (col == level).to_numpy()
            yy, pp = y[m], pred[m]
            rows.append({"slice": g, "group": level, "n": int(m.sum()), "dropout_rate": round(float(yy.mean()), 3),
                         "recall": round(float(recall_score(yy, pp, zero_division=0)), 3),
                         "precision": round(float(precision_score(yy, pp, zero_division=0)), 3),
                         "fpr": round(float(((pp == 1) & (yy == 0)).sum() / max((yy == 0).sum(), 1)), 3)})
    return rows


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(METADATA_PATH))
    model = joblib.load(MODEL_PATH)
    others = joblib.load(ARTIFACT_DIR / "comparison_models.joblib")
    models = {**others, meta["model_name"]: model}
    val = pd.read_csv(SPLIT_DIR / "val.csv")
    test = pd.read_csv(SPLIT_DIR / "test.csv")
    Xva, yva = val[RAW_FEATURES], val[TARGET_COL].to_numpy()
    Xte, yte = test[RAW_FEATURES], test[TARGET_COL].to_numpy()
    t_star = meta["decision_threshold"]

    # ---- comparison table: each model at ITS OWN validation-cost-optimal threshold ----
    comparison, test_scores = {}, {}
    for name in ["B0_dummy_prior", "B1_heuristic_rule", "B2_logreg_balanced", "M1_random_forest_balanced",
                 "M2_lightgbm_weighted", "M3_lightgbm_unweighted"]:
        m = models[name]
        p_te = m.predict_proba(Xte)[:, 1]
        test_scores[name] = p_te
        if name == "B1_heuristic_rule":
            t = 0.5  # rule is already binary: flagged groups have p=rate_flagged > 0.5
        elif name == meta["model_name"]:
            t = t_star
        else:  # same pooled OOF+validation procedure as the selected model (from train.py)
            t = meta["comparison_thresholds"][name]
        comparison[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in op_metrics(yte, p_te, t).items()}

    p = test_scores[meta["model_name"]]
    selected_at_05 = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in op_metrics(yte, p, 0.5).items()}
    ci = bootstrap_ci(yte, p, t_star)

    # ---- cost-ratio sensitivity: threshold re-chosen on the SAME pooled OOF+validation
    #      scores used by train.py, then applied to test ----
    pooled = pd.read_csv(REPORT_DIR / "pooled_scores_selected.csv")
    sensitivity = []
    for ratio in (2, 3, 5, 10):
        t = opt_threshold(pooled["y"].to_numpy(), pooled["p"].to_numpy(), cfn=ratio, cfp=1)
        om = op_metrics(yte, p, t)
        sensitivity.append({"fn_fp_cost_ratio": ratio, "threshold": t, "test_cost_per_100_at_this_ratio":
                            round(float((ratio * om["fn"] + om["fp"]) / len(yte) * 100), 1), "recall": round(om["recall"], 3),
                            "precision": round(om["precision"], 3), "flag_rate": round(om["flag_rate"], 3)})

    slices = slice_table(test, yte, p, t_star)

    # ---- permutation importance on VALIDATION (raw input columns) ----
    pi = permutation_importance(model, Xva, yva, scoring="average_precision", n_repeats=10, random_state=0, n_jobs=-1)
    imp = sorted(zip(RAW_FEATURES, pi.importances_mean, pi.importances_std), key=lambda r: -r[1])[:10]

    out = {"model_version": meta["model_version"], "decision_threshold": t_star, "test_rows": int(len(yte)),
           "test_dropout_rate": round(float(yte.mean()), 4), "comparison_on_test": comparison,
           "selected_model_at_0.5": selected_at_05, "bootstrap_95ci_selected": ci,
           "cost_ratio_sensitivity": sensitivity, "slices": slices,
           "permutation_importance_val": [{"feature": f, "mean": round(float(m), 4), "std": round(float(s), 4)} for f, m, s in imp]}
    json.dump(out, open(REPORT_DIR / "test_metrics.json", "w"), indent=2)

    # ---------------- figures ----------------
    # (1) PR curves
    fig, ax = plt.subplots(figsize=(4.2, 3.3))
    for i, name in enumerate(["B1_heuristic_rule", "B2_logreg_balanced", "M2_lightgbm_weighted", meta["model_name"]]):
        pr, rc, _ = precision_recall_curve(yte, test_scores[name])
        ax.plot(rc, pr, lw=2 if name == meta["model_name"] else 1.4, color=PALETTE[[3, 1, 2, 0][i]],
                label=f"{LABELS[name]} (AP {comparison[name]['pr_auc']:.3f})")
    ax.axhline(yte.mean(), color=NEUTRAL, ls="--", lw=1, label=f"B0 prior ({yte.mean():.3f})")
    om = comparison[meta["model_name"]]
    ax.plot(om["recall"], om["precision"], "o", ms=7, color=PALETTE[0], mec="white", mew=1.5)
    ax.annotate(f"operating point t={t_star}", (om["recall"], om["precision"]), xytext=(-110, -28),
                textcoords="offset points", fontsize=8, arrowprops={"arrowstyle": "-", "color": NEUTRAL})
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0.2, 1.02)
    ax.set_title("Precision-Recall on held-out test set", fontsize=9, loc="left")
    ax.legend(fontsize=6.5, loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "pr_curves.png"); plt.close(fig)

    # (2) confusion matrix
    fig, ax = plt.subplots(figsize=(2.9, 2.6))
    cm = np.array([[om["tn"], om["fp"]], [om["fn"], om["tp"]]])
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=11, color="#0b0b0b")
    ax.set_xticks([0, 1], ["Pred: stay", "Pred: dropout"]); ax.set_yticks([0, 1], ["True: stay", "True: dropout"])
    ax.grid(False); ax.set_title(f"Confusion matrix (test, t={t_star})", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrix.png"); plt.close(fig)

    # (3) threshold vs cost on validation
    sel = json.load(open(REPORT_DIR / "model_selection.json"))
    curve = pd.DataFrame(sel["threshold_curve"])
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(curve.threshold, curve.cost, color=PALETTE[0], lw=2)
    ax.axvline(t_star, color=PALETTE[1], lw=1.2, ls="--")
    ax.text(t_star + 0.01, curve.cost.max() * 0.95, f"chosen t={t_star}", color="#52514e", fontsize=8)
    ax.axvline(0.5, color=NEUTRAL, lw=1, ls=":")
    ax.text(0.51, curve.cost.max() * 0.85, "default 0.5", color="#52514e", fontsize=8)
    ax.set_xlabel("Decision threshold"); ax.set_ylabel("Cost (units, 3,760 rows)")
    ax.set_title("Threshold selection: train OOF + validation", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "threshold_cost.png"); plt.close(fig)

    # (4) permutation importance
    fig, ax = plt.subplots(figsize=(4.2, 2.9))
    names = [f.replace("curricular_units_", "cu_") for f, _, _ in imp][::-1]
    ax.barh(names, [m for _, m, _ in imp][::-1], xerr=[s for _, _, s in imp][::-1], color=PALETTE[0],
            height=0.6, error_kw={"lw": 0.8, "ecolor": "#52514e"})
    ax.set_xlabel("Drop in validation PR-AUC when shuffled"); ax.tick_params(axis="y", labelsize=7)
    ax.set_title("Permutation importance (top 10 inputs)", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "permutation_importance.png"); plt.close(fig)

    # (5) calibration
    fig, ax = plt.subplots(figsize=(2.9, 2.6))
    fx, fy = calibration_curve(yte, p, n_bins=8, strategy="quantile")
    ax.plot([0, 1], [0, 1], color=NEUTRAL, ls="--", lw=1)
    ax.plot(fy, fx, "o-", color=PALETTE[0], lw=2, ms=4)
    ax.set_xlabel("Mean predicted score"); ax.set_ylabel("Observed dropout rate")
    ax.set_title("Reliability (test)", fontsize=9, loc="left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "calibration.png"); plt.close(fig)

    c = comparison[meta["model_name"]]
    print(f"TEST  {meta['model_name']} @t={t_star}: PR-AUC={c['pr_auc']} ROC-AUC={c['roc_auc']} "
          f"F1-macro={c['f1_macro']} recall={c['recall']} precision={c['precision']} cost/100={c['cost_per_100']}")
    print("95% CI:", ci)
    for n, r in comparison.items():
        print(f"  {n:<28} t={r['threshold']:<5} PR-AUC={r['pr_auc']:<7} F1m={r['f1_macro']:<7} rec={r['recall']:<7} prec={r['precision']:<7} cost/100={r['cost_per_100']}")


if __name__ == "__main__":
    main()
