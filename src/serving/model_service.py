"""
model_service.py
----------------
Model loading + scoring, kept separate from the web layer (app.py) and reused by the
batch CLI. Loading happens ONCE at process start; scoring never touches training code.

Degradation ladder (reliability):
  1. model        -> serialized Pipeline.predict_proba
  2. fallback_heuristic -> transparent rule (baselines.py) with train-set group rates
  3. fallback_prior     -> training dropout prior (if even the rule cannot be evaluated)
Every response carries `source` so downstream users and monitoring can see degradation.
"""
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.baselines import rule_flags
from src.config import HIGH_RISK_CUTOFF, METADATA_PATH, MODEL_PATH, RAW_FEATURES

log = logging.getLogger("model_service")


class ModelService:
    def __init__(self, model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
        self.model, self.metadata, self.load_error = None, {}, None
        self.loaded_at = time.time()
        try:
            self.metadata = json.load(open(metadata_path))
            self.model = joblib.load(model_path)
            log.info("Loaded model %s (threshold %.2f)", self.version, self.threshold)
        except Exception as exc:  # service still starts -> serves fallback, /health says degraded
            self.load_error = repr(exc)
            log.error("MODEL LOAD FAILED: %s -> serving fallback only", exc)
        fb = self.metadata.get("fallback", {})
        self.p_flagged = fb.get("p_flagged", 0.62)
        self.p_not_flagged = fb.get("p_not_flagged", 0.10)
        self.prior = fb.get("prior", 0.32)

    # ---------- properties ----------
    @property
    def ready(self) -> bool:
        return self.model is not None

    @property
    def version(self) -> str:
        return self.metadata.get("model_version", "unavailable")

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("decision_threshold", 0.5))

    def band(self, p: float) -> str:
        return "high" if p >= HIGH_RISK_CUTOFF else ("medium" if p >= self.threshold else "low")

    # ---------- input diagnostics (do not block; reported back to caller) ----------
    def input_warnings(self, record: dict) -> list:
        w = []
        imputed = [k for k in RAW_FEATURES if record.get(k) is None]
        if imputed:
            w.append(f"imputed_missing:{','.join(imputed)}")
        ranges = self.metadata.get("feature_ranges", {})
        clipped = [k for k, (lo, hi) in ranges.items()
                   if record.get(k) is not None and not lo <= record[k] <= hi]
        if clipped:
            w.append(f"clipped_to_training_range:{','.join(clipped)}")
        cats = self.metadata.get("known_categories", {})
        unseen = [k for k, known in cats.items() if record.get(k) is not None and record[k] not in known]
        if unseen:
            w.append(f"unseen_category_mapped_to_infrequent:{','.join(unseen)}")
        return w

    # ---------- scoring ----------
    def _frame(self, records: list) -> pd.DataFrame:
        df = pd.DataFrame.from_records(records)
        for c in RAW_FEATURES:
            if c not in df.columns:
                df[c] = np.nan
        return df[RAW_FEATURES].astype(float)

    def score_frame(self, X: pd.DataFrame):
        """Vectorized scoring for many rows. Returns (probabilities, source)."""
        if self.model is not None:
            try:
                return self.model.predict_proba(X)[:, 1], "model"
            except Exception as exc:
                log.exception("Model scoring failed, using heuristic fallback: %s", exc)
        try:
            flags = rule_flags(X)
            return np.where(flags, self.p_flagged, self.p_not_flagged), "fallback_heuristic"
        except Exception as exc:
            log.exception("Heuristic fallback failed, using prior: %s", exc)
            return np.full(len(X), self.prior), "fallback_prior"

    def predict_one(self, record: dict) -> dict:
        p, source = self.score_frame(self._frame([record]))
        p = float(p[0])
        return {"student_id": record.get("student_id", ""), "dropout_probability": round(p, 4),
                "predicted_label": int(p >= self.threshold), "risk_band": self.band(p),
                "decision_threshold": self.threshold, "model_version": self.version, "source": source,
                "warnings": self.input_warnings(record)}
