"""
robustness_check.py
-------------------
Fires edge-case and malformed payloads at the real FastAPI app (in-process TestClient)
and at the batch CLI, and records what the system does. Output: reports/robustness.json

Run:  python -m scripts.robustness_check
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.config import INFERENCE_DIR, OUTPUT_DIR, REPORT_DIR
from src.serving import app as app_module
from src.serving import predict_batch
from src.serving.model_service import ModelService
from src.serving.schemas import REQUIRED_FIELDS


def base_record():
    r = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").iloc[1].to_dict()
    return {k: (v if k == "student_id" else (int(v) if float(v).is_integer() else float(v))) for k, v in r.items()}


class Broken:
    def predict_proba(self, X):
        raise RuntimeError("simulated model crash")


def main():
    rec = base_record()
    minimal = {k: rec[k] for k in ["student_id"] + REQUIRED_FIELDS}
    cases = [
        ("Valid complete record", rec),
        ("All 29 optional fields omitted (id + 7 required sent)", minimal),
        ("Optional field explicitly null", {**rec, "admission_grade": None}),
        ("Unseen category code (course=9999)", {**rec, "course": 9999}),
        ("Extreme but plausible outlier (55 units enrolled & approved)",
         {**rec, "curricular_units_1st_sem_enrolled": 55, "curricular_units_1st_sem_approved": 55}),
        ("Impossible value (age = -5)", {**rec, "age_at_enrollment": -5}),
        ("Wrong type (age = 'twenty')", {**rec, "age_at_enrollment": "twenty"}),
        ("Fractional value for integer field (units = 6.5)", {**rec, "curricular_units_2nd_sem_enrolled": 6.5}),
        ("Missing required field (tuition_fees_up_to_date)", {k: v for k, v in rec.items() if k != "tuition_fees_up_to_date"}),
        ("Logical inconsistency (approved > enrolled)", {**rec, "curricular_units_2nd_sem_approved": 30,
                                                          "curricular_units_2nd_sem_enrolled": 6}),
        ("Unknown extra field (typo 'agee')", {**rec, "agee": 20}),
        ("Empty JSON object", {}),
    ]
    results = []
    with TestClient(app_module.app) as c:
        for name, payload in cases:
            r = c.post("/predict", json=payload)
            b = r.json()
            results.append({"case": name, "http": r.status_code,
                            "outcome": (f"p={b['dropout_probability']}, band={b['risk_band']}, source={b['source']}"
                                        if r.status_code == 200 else b["detail"][0]["msg"][:90]),
                            "warnings": b.get("warnings", [])})
        r = c.post("/predict", content=b"{not json", headers={"Content-Type": "application/json"})
        results.append({"case": "Malformed JSON body", "http": r.status_code,
                        "outcome": r.json()["detail"][0]["msg"][:90], "warnings": []})

        # model crashes at scoring time -> heuristic fallback, still HTTP 200, flagged
        svc = app_module.STATE["service"]
        real = svc.model
        svc.model = Broken()
        r = c.post("/predict", json=rec)
        results.append({"case": "Model raises during scoring", "http": r.status_code,
                        "outcome": f"p={r.json()['dropout_probability']}, source={r.json()['source']}", "warnings": []})
        svc.model = real

    # model artifact missing at startup -> /health 503 degraded, /predict served by fallback
    app_module.STATE["service"] = ModelService(model_path=Path("artifacts/does_not_exist.joblib"))
    c = TestClient(app_module.app)  # no lifespan -> keep the broken service we injected
    h = c.get("/health")
    p = c.post("/predict", json=rec)
    results.append({"case": "Model artifact missing at startup", "http": f"/health {h.status_code}, /predict {p.status_code}",
                    "outcome": f"health={h.json()['status']}; predict source={p.json()['source']}", "warnings": []})

    # batch CLI with dirty rows
    df = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").head(200).astype(object)
    df.loc[0, "age_at_enrollment"] = -3
    df.loc[1, "curricular_units_1st_sem_enrolled"] = "abc"
    df.loc[2, "tuition_fees_up_to_date"] = np.nan
    df.loc[3, "student_id"] = df.loc[4, "student_id"]
    df = df.drop(columns=["gdp"])
    dirty = OUTPUT_DIR / "dirty_batch.csv"
    dirty.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dirty, index=False)
    code = predict_batch.main(["--input", str(dirty), "--output", str(OUTPUT_DIR / "dirty_pred.csv")])
    s = json.load(open(OUTPUT_DIR / "dirty_pred_run_summary.json"))
    results.append({"case": "Batch file: 4 bad rows + missing optional column (gdp)", "http": f"exit code {code}",
                    "outcome": f"scored {s['rows_scored']}, rejected {s['rows_rejected']} -> rejects.csv; gdp imputed",
                    "warnings": list(s["reject_reasons"].keys())})
    df.drop(columns=["tuition_fees_up_to_date"]).to_csv(dirty, index=False)
    code = predict_batch.main(["--input", str(dirty), "--output", str(OUTPUT_DIR / "dirty_pred2.csv")])
    results.append({"case": "Batch file missing a REQUIRED column", "http": f"exit code {code}",
                    "outcome": "aborted before scoring, error logged", "warnings": []})

    json.dump(results, open(REPORT_DIR / "robustness.json", "w"), indent=2)
    for r in results:
        print(f"{str(r['http']):<24} {r['case']:<62} {r['outcome']}  {r['warnings']}")


if __name__ == "__main__":
    main()
