"""
app.py
------
Online inference service (FastAPI).

Run:  uvicorn src.serving.app:app --host 127.0.0.1 --port 8000

Endpoints
  GET  /health      liveness + readiness (200 ok | 503 degraded = model not loaded)
  GET  /model-info  version, threshold, training metadata
  GET  /metrics     rolling latency percentiles, request/error/fallback counters
  POST /predict     score one student (Pydantic-validated; 422 on malformed payloads)

Error contract: every error returns JSON {"error", "detail", "request_id"}; every
response carries an X-Request-ID header so a log line can be traced to a request.
"""
import json
import logging
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.config import LOG_DIR
from src.serving.model_service import ModelService
from src.serving.schemas import HealthResponse, PredictionResponse, StudentRecord

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("api")

# Prediction log (JSON lines) = the raw material for drift monitoring and later label joins
pred_logger = logging.getLogger("predictions")
pred_logger.setLevel(logging.INFO)
pred_logger.propagate = False
_fh = logging.FileHandler(LOG_DIR / "predictions.jsonl")
_fh.setFormatter(logging.Formatter("%(message)s"))
pred_logger.addHandler(_fh)

STATE = {"service": None, "counters": Counter(), "latencies": deque(maxlen=5000)}


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["service"] = ModelService()          # eager load once, not per request
    yield


app = FastAPI(title="Student Dropout Risk API", version="1.0.0", lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = rid
    t0 = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Request-ID"] = rid
    response.headers["X-Latency-ms"] = f"{ms:.2f}"
    if request.url.path == "/predict":
        STATE["latencies"].append(ms)
        STATE["counters"][f"status_{response.status_code}"] += 1
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    STATE["counters"]["rejected_422"] += 1
    detail = [{"field": ".".join(str(x) for x in e["loc"][1:]) or "body", "msg": e["msg"]} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"error": "validation_error", "detail": detail,
                                                  "request_id": request.state.request_id})


@app.exception_handler(Exception)
async def unhandled_error(request: Request, exc: Exception):
    log.exception("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"error": "internal_error", "detail": "unexpected server error",
                                                  "request_id": getattr(request.state, "request_id", "")})


@app.get("/health", response_model=HealthResponse)
def health():
    svc = STATE["service"]
    body = {"status": "ok" if svc.ready else "degraded", "model_loaded": svc.ready,
            "model_version": svc.version if svc.ready else None,
            "uptime_s": round(time.time() - svc.loaded_at, 1)}
    return JSONResponse(status_code=200 if svc.ready else 503, content=body)


@app.get("/model-info")
def model_info():
    m = STATE["service"].metadata
    keys = ["model_version", "model_name", "created_utc", "decision_threshold", "cost_assumption",
            "train_rows", "train_dropout_rate", "validation_metrics_at_threshold", "fallback", "environment"]
    return {k: m.get(k) for k in keys}


@app.get("/metrics")
def metrics():
    lat = np.array(STATE["latencies"]) if STATE["latencies"] else np.array([0.0])
    c = STATE["counters"]
    total = sum(v for k, v in c.items() if k.startswith("status_"))
    return {"requests_total": total, "counters": dict(c),
            "error_rate": round((total - c.get("status_200", 0)) / total, 4) if total else 0.0,
            "fallback_rate": round(c.get("fallback", 0) / max(c.get("status_200", 1), 1), 4),
            "latency_ms_window": {"p50": round(float(np.percentile(lat, 50)), 2),
                                  "p95": round(float(np.percentile(lat, 95)), 2),
                                  "p99": round(float(np.percentile(lat, 99)), 2), "n": int(len(STATE["latencies"]))}}


@app.post("/predict", response_model=PredictionResponse,
          responses={422: {"description": "Malformed or out-of-range payload"}})
def predict(record: StudentRecord, request: Request):
    t0 = time.perf_counter()
    svc = STATE["service"]
    out = svc.predict_one(record.model_dump())
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    if out["source"] != "model":
        STATE["counters"]["fallback"] += 1
    pred_logger.info(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                                 "request_id": request.state.request_id, **out,
                                 "inputs": record.model_dump(exclude={"student_id"})}))
    return out
