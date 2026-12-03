"""
predict_batch.py
----------------
Production-style batch scoring CLI (e.g. nightly / end-of-semester scoring of a cohort).

Run:
  python -m src.serving.predict_batch --input data/inference/unseen_students.csv \
         --output outputs/predictions.csv [--chunk-size 5000]

Behaviour
  * validates columns: missing REQUIRED column -> exit code 2; missing optional column -> imputed + logged
  * row-level validation with the SAME bounds as the API (schemas.FIELD_SPECS);
    invalid rows go to <output>_rejects.csv with a reason, valid rows are still scored
  * vectorized inference in chunks (bounded memory for large files)
  * writes student_id, probability, label, risk band, model version, timestamp
  * logs status + throughput to logs/batch_scoring.log and a run summary JSON
Exit codes: 0 ok | 1 ok but some rows rejected | 2 fatal input error | 3 scoring failed
"""
import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import HIGH_RISK_CUTOFF, ID_COL, LOG_DIR, RAW_FEATURES
from src.serving.model_service import ModelService
from src.serving.schemas import FIELD_SPECS, REQUIRED_FIELDS

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(LOG_DIR / "batch_scoring.log")])
log = logging.getLogger("predict_batch")


def validate_rows(df: pd.DataFrame) -> pd.Series:
    """Vectorized row validation. Returns a Series of reasons ('' = valid)."""
    reasons = pd.Series("", index=df.index)

    def add(mask, msg):
        reasons.loc[mask & (reasons == "")] = msg

    add(df[ID_COL].isna() | (df[ID_COL].astype(str).str.strip() == ""), "missing student_id")
    for col, (typ, lo, hi, required) in FIELD_SPECS.items():
        raw = df[col]
        num = pd.to_numeric(raw, errors="coerce")
        add(raw.notna() & num.isna(), f"{col}: not numeric")
        if required:
            add(raw.isna(), f"{col}: required value missing")
        add(num.notna() & ((num < lo) | (num > hi)), f"{col}: outside [{lo}, {hi}]")
        if typ is int:
            add(num.notna() & (num % 1 != 0), f"{col}: must be integer")
    for s in ("1st", "2nd"):
        a = pd.to_numeric(df[f"curricular_units_{s}_sem_approved"], errors="coerce")
        e = pd.to_numeric(df[f"curricular_units_{s}_sem_enrolled"], errors="coerce")
        add(a > e, f"{s} sem approved > enrolled")
    add(df[ID_COL].duplicated(keep="first"), "duplicate student_id")
    return reasons


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Batch dropout-risk scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--chunk-size", type=int, default=5000)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log.info("run=%s start input=%s", run_id, args.input)

    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        return 2
    df = pd.read_csv(args.input, dtype={ID_COL: str})
    if ID_COL not in df.columns:
        log.error("Input has no %s column -> cannot produce traceable outputs", ID_COL)
        return 2
    missing_required = [c for c in REQUIRED_FIELDS if c not in df.columns]
    if missing_required:
        log.error("Missing REQUIRED columns %s -> aborting", missing_required)
        return 2
    missing_optional = [c for c in RAW_FEATURES if c not in df.columns]
    if missing_optional:
        log.warning("Optional columns absent, will be imputed: %s", missing_optional)
        for c in missing_optional:
            df[c] = np.nan
    extra = [c for c in df.columns if c not in RAW_FEATURES + [ID_COL]]
    if extra:
        log.warning("Ignoring unexpected columns: %s", extra)
    t_load = time.perf_counter()

    reasons = validate_rows(df)
    valid = df[reasons == ""]
    rejects = df[reasons != ""].assign(reject_reason=reasons[reasons != ""])
    t_valid = time.perf_counter()

    svc = ModelService()
    t_model = time.perf_counter()
    parts, sources = [], set()
    for start in range(0, len(valid), args.chunk_size):
        chunk = valid.iloc[start:start + args.chunk_size]
        X = chunk[RAW_FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        p, source = svc.score_frame(X)
        sources.add(source)
        parts.append(pd.DataFrame({
            ID_COL: chunk[ID_COL].to_numpy(), "dropout_probability": np.round(p, 4),
            "predicted_label": (p >= svc.threshold).astype(int),
            "risk_band": np.where(p >= HIGH_RISK_CUTOFF, "high", np.where(p >= svc.threshold, "medium", "low")),
            "model_version": svc.version, "score_source": source}))
    t_score = time.perf_counter()
    if not parts and len(valid):
        log.error("Scoring produced no output")
        return 3
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[ID_COL])
    out["scored_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    rej_path = args.output.with_name(args.output.stem + "_rejects.csv")
    if len(rejects):
        rejects.to_csv(rej_path, index=False)
    t_end = time.perf_counter()

    summary = {"run_id": run_id, "input": str(args.input), "output": str(args.output),
               "rows_in": int(len(df)), "rows_scored": int(len(out)), "rows_rejected": int(len(rejects)),
               "reject_reasons": rejects["reject_reason"].value_counts().to_dict() if len(rejects) else {},
               "imputed_columns": missing_optional, "score_sources": sorted(sources),
               "model_version": svc.version, "decision_threshold": svc.threshold,
               "flag_rate": round(float(out["predicted_label"].mean()), 4) if len(out) else None,
               "timing_s": {"load": round(t_load - t0, 4), "validate": round(t_valid - t_load, 4),
                            "model_load": round(t_model - t_valid, 4), "score": round(t_score - t_model, 4), "write": round(t_end - t_score, 4),
                            "total": round(t_end - t0, 4)},
               "throughput_rows_per_s": {"scoring_only": round(len(out) / max(t_score - t_model, 1e-9), 1),
                                         "end_to_end": round(len(df) / max(t_end - t0, 1e-9), 1)}}
    json.dump(summary, open(args.output.with_name(args.output.stem + "_run_summary.json"), "w"), indent=2)
    log.info("run=%s done scored=%d rejected=%d total=%.3fs throughput(end-to-end)=%.0f rows/s sources=%s",
             run_id, len(out), len(rejects), t_end - t0, summary["throughput_rows_per_s"]["end_to_end"], sorted(sources))
    return 1 if len(rejects) else 0


if __name__ == "__main__":
    sys.exit(main())
