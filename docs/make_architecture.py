"""Draws docs/architecture.png (swim-lane system diagram).  Run: python docs/make_architecture.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).with_name("architecture.png")
LANES = {  # name: (y_bottom, height, colour)
    "OFFLINE\ntraining": (45, 15, "#2a78d6"),
    "BATCH\ncohort scoring": (31, 12, "#6250d6"),
    "ONLINE\nREST API": (13, 16, "#1baf7a"),
    "MONITORING": (0, 11, "#e34948"),
}
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.set_xlim(0, 100); ax.set_ylim(-0.5, 60.5); ax.axis("off")

for name, (y, h, col) in LANES.items():
    ax.add_patch(FancyBboxPatch((0, y), 100, h, boxstyle="round,pad=0,rounding_size=1.2", fc=col, alpha=0.06, ec=col, lw=0.8))
    ax.text(1.4, y + h / 2, name, rotation=90, ha="center", va="center", fontsize=6.3, color=col, fontweight="bold")


def box(x, y, w, h, title, sub="", fc="#f4f3f0", ec="#8a8985"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.9", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 1.0, title, ha="center", va="top", fontsize=6.6, fontweight="bold", color="#1d1d1b")
    if sub:
        ax.text(x + w / 2, y + h - 3.6, sub, ha="center", va="top", fontsize=5.4, color="#3a3936", linespacing=1.25)
    return (x, y, w, h)


def arrow(p, q, label="", col="#52514e", ls="-", rad=0.0, lx=0, ly=0.8):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, color=col, lw=0.9, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1)
    ax.add_patch(a)
    if label:
        ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=5.3, color=col, ha="center", va="bottom")


R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
L = lambda b: (b[0], b[1] + b[3] / 2)
T = lambda b, dx=0: (b[0] + b[2] / 2 + dx, b[1] + b[3])
Bm = lambda b, dx=0: (b[0] + b[2] / 2 + dx, b[1])

# columns: A 3.5-16.5 | B 19.5-37.5 | C 40.5-59.5 | D 63-78 | E 81.5-98.5
# offline
raw = box(3.5, 47, 13, 11, "UCI CSV", "4,424 students\n36 inputs\nSHA-256 recorded", fc="#e8f0fb")
dp = box(19.5, 47, 18, 11, "data_pipeline.py", "schema checks · dedup\nstratified 70/15/15\nleakage audit")
tr = box(40.5, 47, 19, 11, "train.py", "fit on TRAIN only\n5-fold CV · 6 models\nOOF+val threshold")
art = box(63, 46.2, 15, 12.6, "artifacts/", "model.joblib\nmodel_metadata.json\nreference_profile\n(versioned)", fc="#fff4e0", ec="#eb6834")
ev = box(81.5, 47, 17, 11, "evaluate.py", "TEST used once\nCIs · slices\ncalibration")
arrow(R(raw), L(dp)); arrow(R(dp), L(tr)); arrow(R(tr), L(art), "export", ly=0.4)
arrow(R(art), L(ev), "load", ls="--", ly=0.4)

# batch
cin = box(3.5, 32.5, 13, 9, "cohort CSV", "unseen students", fc="#efedfb")
pb = box(40.5, 32.5, 19, 9, "predict_batch.py", "row checks → rejects.csv\nvectorized · exit codes")
bout = box(81.5, 32.5, 17, 9, "predictions.csv", "id · prob · label\nband · version", fc="#efedfb")
arrow(R(cin), L(pb), "nightly / semester run"); arrow(R(pb), L(bout), "", lx=0)

# online
cli = box(3.5, 21, 13, 7, "Advisor UI", "dashboard / SIS", fc="#e6f6ef")
val = box(19.5, 21, 18, 7, "Pydantic schema", "types · ranges · consistency\nextra=forbid → 422")
svc = box(40.5, 21, 19, 7, "ModelService", "loaded once at startup\nprob → t=0.13 → band")
lg = box(81.5, 21, 17, 7, "predictions.jsonl", "/metrics: p50·p95·p99\nerror · fallback rate")
fb = box(40.5, 14, 19, 5.2, "Fallback ladder", "rule → prior · source flag", fc="#fdecec", ec="#e34948")
hl = box(19.5, 14, 18, 5.2, "GET /health", "200 ok · 503 degraded")
arrow(R(cli), L(val)); ax.text(18, 25.6, "POST", fontsize=5.0, color="#52514e", ha="center")
arrow(R(val), L(svc)); arrow(R(svc), L(lg), "response + log line")
arrow(Bm(svc), T(fb), "", col="#e34948", ls="--")
ax.text(49.3, 20.1, "on failure", fontsize=5.0, color="#e34948", ha="right", va="center")

# monitoring
dec = box(19.5, 1.5, 58.5, 8, "Decision", "OK · WARN  |  ALERT (drift) → retrain trigger: re-run offline plane, challenger vs champion\n"
          "ALERT (data quality) → block retraining, page data owner", fc="#fdecec", ec="#e34948")
dr = box(81.5, 1.5, 17, 8, "drift.py", "PSI + KS · score PSI\ndata quality vs\nreference profile")
arrow(L(dr), R(dec))
arrow(Bm(lg), T(dr), "live inputs\n+ scores", lx=4.5, ly=-2)

# artifact loads (orange)
OR = "#eb6834"
arrow(Bm(art, -4), (pb[0] + pb[2] - 1, pb[1] + pb[3]), "load", col=OR, lx=0.5, ly=-0.5)
arrow(Bm(art, 2), (svc[0] + svc[2] - 0.5, svc[1] + svc[3]), "load", col=OR, rad=-0.05, lx=4.0, ly=-4)

fig.tight_layout(pad=0.2)
fig.savefig(OUT, dpi=300)
print("wrote", OUT)
