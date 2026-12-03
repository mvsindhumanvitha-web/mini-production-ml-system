"""Plots PSI per feature for the three simulated batches -> reports/figures/drift_psi.png"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import FIG_DIR, PALETTE, REPORT_DIR


def main():
    runs = {n: json.load(open(REPORT_DIR / f"drift_{n}.json")) for n in ("stable", "drifted", "quality_incident")}
    psi = {n: {r["feature"]: r["psi"] for r in d["features"]} for n, d in runs.items()}
    feats = sorted(psi["drifted"], key=lambda f: -max(psi["drifted"][f], psi["quality_incident"][f]))[:10]
    feats = feats + ["model score"]
    for n, d in runs.items():
        psi[n]["model score"] = d["prediction_drift"]["score_psi"]
    y = np.arange(len(feats))[::-1]
    fig, ax = plt.subplots(figsize=(4.4, 3.5))
    labels = {"stable": "stable (unseen test)", "drifted": "economic shock", "quality_incident": "data-quality incident"}
    for i, (n, col) in enumerate(zip(runs, (PALETTE[2], PALETTE[4], PALETTE[3]))):
        ax.barh(y + (1 - i) * 0.26, [min(psi[n][f], 1.0) for f in feats], height=0.24, color=col, label=labels[n])
    ax.axvline(0.10, color="#8a8985", ls=":", lw=1); ax.axvline(0.25, color="#52514e", ls="--", lw=1)
    ax.text(0.105, -0.95, "warn", fontsize=6.5, color="#52514e"); ax.text(0.255, -0.95, "alert", fontsize=6.5, color="#52514e")
    ax.set_yticks(y, [f.replace("curricular_units_", "cu_") for f in feats], fontsize=7)
    ax.set_xlabel("PSI vs training reference (capped at 1.0)", fontsize=7.5)
    ax.set_ylim(-1.3, len(feats) - 0.4)
    ax.tick_params(axis="x", labelsize=7)
    ax.set_title("Drift monitor on three simulated batches", fontsize=9, loc="left")
    ax.legend(fontsize=6.8, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=3, handlelength=1.2, columnspacing=0.8)
    fig.tight_layout(); fig.savefig(FIG_DIR / "drift_psi.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
