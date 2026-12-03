# Student Dropout Risk — Mini Production ML System

End-to-end production ML system for **MLME Graded Assignment 1** (BITS Pilani WILP, ML Model Engineering).
It predicts whether a university student will **drop out** so that academic advisors can intervene early,
and covers the full lifecycle: leak-free preprocessing → baseline & model engineering → serialized
artifacts → **FastAPI online service** + **batch CLI** → latency/throughput profiling → robustness checks →
PSI/KS drift monitoring with fallback logic.

> Author: **Sindhu Manvitha M V** (2025EM1100349) · Dataset: UCI #697 *Predict Students' Dropout and Academic Success* (CC BY 4.0)

![architecture](docs/architecture.png)

## Headline results (held-out test set, 664 students, used once)

| Model | PR-AUC | Recall | Precision | Cost / 100 students* |
|---|---|---|---|---|
| B0 Dummy (prior) | 0.322 | 1.000 | 0.322 | 67.8 |
| B1 Heuristic rule | 0.695 | 0.757 | 0.814 | 44.7 |
| B2 Logistic regression (balanced) | 0.908 | 0.921 | 0.644 | 29.2 |
| **M3 LightGBM (selected), t = 0.13** | **0.919** | **0.930** | **0.628** | **29.1** |

\*cost = 5 × missed dropout + 1 × unnecessary outreach (see report §2.3). Full numbers: `reports/test_metrics.json`.
Online API (1 uvicorn worker, 2 vCPU): **p50 ≈ 15 ms, p95 ≈ 22 ms, p99 ≈ 28 ms**; batch CLI ≈ **55k rows/s** scoring
(`reports/benchmark.json`).

## Repository layout

```
mini-production-ml-system/
├── README.md                 quick-start, curl / batch examples (this file)
├── requirements.txt          pinned direct dependencies (tested on Python 3.13)
├── requirements-lock.txt     full lock: all 41 direct + transitive packages at exact versions
├── Makefile, Dockerfile      convenience targets; optional container for the API
├── data/
│   ├── raw/                  original UCI CSV (+ data/README.md with source & licence)
│   ├── splits/               generated train/val/test (stratified 70/15/15)
│   ├── inference/            unseen_students.csv (test students, no labels)
│   └── monitoring/           simulated production batches for drift checks
├── artifacts/                model.joblib (full sklearn Pipeline), model_metadata.json, reference_profile.json
├── src/
│   ├── config.py             paths, feature groups, cost assumptions (single source of truth)
│   ├── data_pipeline.py      ingestion, validation, leak-free stratified split, leakage audit
│   ├── features.py           FeatureEngineer + ClipToTrainRange (Pipeline steps -> no train/serve skew)
│   ├── baselines.py          heuristic rule (baseline AND serving fallback)
│   ├── train.py              baselines + candidates, CV tuning, OOF+val threshold, artifact export
│   ├── evaluate.py           one-time test evaluation, CIs, slices, figures
│   ├── serving/
│   │   ├── app.py            FastAPI: /health /predict /metrics /model-info
│   │   ├── schemas.py        Pydantic input/output contracts (bounds shared with batch CLI)
│   │   ├── model_service.py  model loading, scoring, fallback ladder
│   │   ├── predict_batch.py  production-style batch scoring CLI
│   │   └── benchmark.py      latency percentiles + throughput profiling
│   └── monitoring/
│       ├── drift.py          PSI + KS + data-quality + prediction-drift monitor
│       └── simulate_batches.py
├── scripts/                  reproduce.sh (everything), robustness_check.py, verify_reproduction.py
├── tests/                    22 pytest tests (schemas, leakage, parity, API, batch)
├── reports/                  all metrics as JSON + figures/ used in the PDF report
├── docs/                     architecture diagrams + copy of the submitted PDF report
└── runs/                     (git-ignored) every rerun lands here, never in reports/ or artifacts/
```

## Quick start

```bash
git clone https://github.com/mvsindhumanvitha-web/mini-production-ml-system.git
cd mini-production-ml-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt   # exact environment used for the submitted results

bash scripts/reproduce.sh          # runs every step into runs/<timestamp>/ and verifies it (~6 min on 2 vCPU)
```

Step by step (all commands from the repository root). Set `MLME_RUN_DIR` first so that the
results go to a scratch folder instead of overwriting the submitted evidence (see *Reproducibility* below):

```bash
export MLME_RUN_DIR=runs/manual    # Windows PowerShell: $env:MLME_RUN_DIR="runs/manual"
python -m src.data_pipeline        # 1. validate + split + leakage audit  -> runs/manual/reports/leakage_audit.json
python -m src.train                # 2. train + select + threshold         -> runs/manual/artifacts/
python -m src.evaluate             # 3. test-set evaluation + figures      -> runs/manual/reports/test_metrics.json
python -m pytest -q                # 4. 22 tests
python -m scripts.verify_reproduction runs/manual   # (after the other steps) compare with the submitted evidence
```

### Online API

```bash
uvicorn src.serving.app:app --host 127.0.0.1 --port 8000
# Swagger UI: http://127.0.0.1:8000/docs
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{
  "student_id": "S99001", "course": 9500, "age_at_enrollment": 19, "tuition_fees_up_to_date": 1,
  "curricular_units_1st_sem_enrolled": 6, "curricular_units_1st_sem_approved": 2,
  "curricular_units_2nd_sem_enrolled": 6, "curricular_units_2nd_sem_approved": 1 }'
```

Only `student_id` plus 7 required inputs are needed; the other 29 inputs are optional and imputed by the pipeline (reported in `warnings`).
Malformed payloads return **HTTP 422** with `{"error","detail","request_id"}`. If the model cannot score, the
response is served by the heuristic fallback and marked `"source": "fallback_heuristic"`; `/health` returns 503
(`degraded`) when no model is loaded.

### Batch scoring

```bash
python -m src.serving.predict_batch --input data/inference/unseen_students.csv --output outputs/predictions.csv
```

Writes `predictions.csv` (student_id, probability, label, risk band, model version, timestamp),
`predictions_rejects.csv` (invalid rows + reason) and `predictions_run_summary.json` (counts, timings, throughput).
Exit codes: 0 ok · 1 some rows rejected · 2 fatal input error · 3 scoring failed.

### Profiling, robustness, monitoring

```bash
# with MLME_RUN_DIR=runs/manual set as above
python -m src.serving.benchmark                         # -> runs/manual/reports/benchmark.json
python -m scripts.robustness_check                      # -> runs/manual/reports/robustness.json
python -m src.monitoring.simulate_batches
python -m src.monitoring.drift --batch data/monitoring/batch_drifted.csv --name drifted
```

## Reproducibility: why a rerun never changes the numbers in the PDF

| Kind of number | Example | Same after a rerun? | How it is guaranteed |
|---|---|---|---|
| Model results | PR-AUC, recall, threshold, slices, drift PSI, batch predictions | **Yes, identical** | fixed `random_state=42`, fixed data (SHA-256 checked), locked library versions (`requirements-lock.txt`), test set used once |
| Model version | `dropout-lightgbm-unweighted-v1.0.0+data.54918d85` | **Yes, identical** | built from the release number + data hash, **not** from a timestamp |
| Speed | latency ms, requests/s, rows/s | No — depends on the computer and its load at that moment | reruns never overwrite the submitted `reports/benchmark.json`; they must instead *meet the same requirements* (p95 ≤ 100 ms, 0 errors, 100k rows ≤ 60 s) |

- `reports/`, `artifacts/`, `outputs/` in this repository = the **submitted evidence** quoted in the PDF.
- `bash scripts/reproduce.sh` writes everything to `runs/<timestamp>/` (git-ignored) and finishes with
  `scripts/verify_reproduction.py`, which prints **IDENTICAL** for every deterministic result and
  **PASS/FAIL** for each performance requirement, next to the submitted values. A recorded example is in
  `reports/reproduction_check.txt`.
- `artifacts/comparison_models.joblib` (27 MB) is git-ignored; `python -m src.train` regenerates it before `evaluate`.
- If you ever overwrite the evidence by mistake: `git checkout -- reports artifacts outputs` restores it.
