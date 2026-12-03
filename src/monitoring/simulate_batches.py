"""
simulate_batches.py
-------------------
Creates three "production" batches to exercise the drift monitor:

  batch_stable.csv          unseen test students, same distribution as training -> expect OK
  batch_drifted.csv         economic shock + fee-policy change (covariate drift)  -> expect ALERT
  batch_quality_incident.csv upstream export bug: missing admission grades + new course code
                            (data-quality failure, not real drift)               -> expect ALERT

Run:  python -m src.monitoring.simulate_batches
"""
import numpy as np
import pandas as pd

from src.config import INFERENCE_DIR, ROOT

OUT = ROOT / "data" / "monitoring"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    base = pd.read_csv(INFERENCE_DIR / "unseen_students.csv")
    base.to_csv(OUT / "batch_stable.csv", index=False)

    d = base.copy()
    n = len(d)
    d["unemployment_rate"] += 3.5          # recession
    d["gdp"] -= 3.0
    d["inflation_rate"] += 2.0
    payers = d.index[d["tuition_fees_up_to_date"] == 1]
    d.loc[rng.choice(payers, int(0.25 * len(payers)), replace=False), "tuition_fees_up_to_date"] = 0
    d.loc[rng.choice(d.index, int(0.15 * n), replace=False), "debtor"] = 1
    older = rng.choice(d.index, int(0.5 * n), replace=False)
    d.loc[older, "age_at_enrollment"] += 3
    hit = rng.choice(d.index, int(0.4 * n), replace=False)
    d.loc[hit, "curricular_units_2nd_sem_approved"] = (d.loc[hit, "curricular_units_2nd_sem_approved"] - rng.integers(1, 3, len(hit))).clip(lower=0)
    d.loc[hit, "curricular_units_2nd_sem_grade"] = (d.loc[hit, "curricular_units_2nd_sem_grade"] - 1.5).clip(lower=0)
    d.to_csv(OUT / "batch_drifted.csv", index=False)

    q = base.copy()
    q.loc[rng.choice(q.index, int(0.12 * n), replace=False), "admission_grade"] = np.nan
    q.loc[rng.choice(q.index, int(0.05 * n), replace=False), "course"] = 9999
    q.to_csv(OUT / "batch_quality_incident.csv", index=False)
    print(f"wrote 3 batches of {n} rows to {OUT}")


if __name__ == "__main__":
    main()
