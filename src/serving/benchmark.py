"""
benchmark.py
------------
Empirical latency / throughput profiling.

Run:  python -m src.serving.benchmark [--requests 2000]

What it measures (all numbers written to reports/benchmark.json)
  1. Model-only latency      : ModelService.predict_one in-process (no HTTP)
  2. API sequential latency  : real uvicorn server, one client, keep-alive -> p50/p95/p99
  3. API under load          : concurrent async clients (8 and 32 in flight), 1 vs 2 workers
  4. Batch CLI throughput    : records/sec for 1k, 10k, 100k-row files
"""
import argparse
import asyncio
import json
import os
import platform
import subprocess
import sys
import time

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIG_DIR, INFERENCE_DIR, NEUTRAL, OUTPUT_DIR, PALETTE, REPORT_DIR, ROOT
from src.serving.model_service import ModelService

PORT = 8011
URL = f"http://127.0.0.1:{PORT}"


def pct(a):
    a = np.asarray(a)
    return {"n": int(len(a)), "mean": round(float(a.mean()), 2), "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2), "p99": round(float(np.percentile(a, 99)), 2),
            "max": round(float(a.max()), 2)}


def payloads(n=300):
    df = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").head(n)
    recs = []
    for r in df.to_dict(orient="records"):
        recs.append({k: (v if k == "student_id" else (int(v) if float(v).is_integer() else float(v))) for k, v in r.items()})
    return recs


def start_server(workers: int):
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.app:app", "--host", "127.0.0.1",
                             "--port", str(PORT), "--workers", str(workers), "--log-level", "warning"],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            if httpx.get(f"{URL}/health", timeout=1).status_code == 200:
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    proc.kill()
    raise RuntimeError("server did not become healthy")


def sequential(recs, n):
    lat, errors = [], 0
    with httpx.Client(base_url=URL, timeout=10) as c:
        for i in range(50):  # warm-up, not recorded
            c.post("/predict", json=recs[i % len(recs)])
        t0 = time.perf_counter()
        for i in range(n):
            s = time.perf_counter()
            r = c.post("/predict", json=recs[i % len(recs)])
            lat.append((time.perf_counter() - s) * 1000)
            errors += r.status_code != 200
        wall = time.perf_counter() - t0
    return {**pct(lat), "throughput_rps": round(n / wall, 1), "error_rate": errors / n}, lat


async def _load(recs, n, concurrency):
    lat, errors = [], 0
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=URL, timeout=30, limits=limits) as c:
        async def one(i):
            nonlocal errors
            async with sem:
                s = time.perf_counter()
                r = await c.post("/predict", json=recs[i % len(recs)])
                lat.append((time.perf_counter() - s) * 1000)
                errors += r.status_code != 200
        await asyncio.gather(*[one(i) for i in range(50)])  # warm-up
        lat.clear()
        t0 = time.perf_counter()
        await asyncio.gather(*[one(i) for i in range(n)])
        wall = time.perf_counter() - t0
    return {**pct(lat), "concurrency": concurrency, "throughput_rps": round(n / wall, 1), "error_rate": errors / n}


def batch_throughput(sizes=(1_000, 10_000, 100_000)):
    from src.serving import predict_batch
    base = pd.read_csv(INFERENCE_DIR / "unseen_students.csv")
    out = []
    for n in sizes:
        df = base.sample(n, replace=True, random_state=0).reset_index(drop=True)
        df["student_id"] = [f"B{i:07d}" for i in range(n)]
        path = INFERENCE_DIR / f"bench_{n}.csv"
        df.to_csv(path, index=False)
        o = OUTPUT_DIR / f"bench_{n}_pred.csv"
        predict_batch.main(["--input", str(path), "--output", str(o), "--chunk-size", "20000"])
        s = json.load(open(o.with_name(o.stem + "_run_summary.json")))
        out.append({"rows": n, **s["timing_s"], **s["throughput_rows_per_s"]})
        path.unlink()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=2000)
    args = ap.parse_args()
    recs = payloads()
    res = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                           "cpu_count": os.cpu_count(), "processor": platform.processor() or "n/a"}}

    # 1) model only
    svc = ModelService()
    for r in recs[:50]:
        svc.predict_one(r)
    lat = []
    for i in range(1000):
        s = time.perf_counter()
        svc.predict_one(recs[i % len(recs)])
        lat.append((time.perf_counter() - s) * 1000)
    res["model_only_ms"] = pct(lat)
    # where does single-row time go? time each Pipeline step separately
    pipe = svc.model
    steps = {"dataframe_build": [], "feature_engineering": [], "preprocess": [], "lightgbm_predict": []}
    for i in range(500):
        t = [time.perf_counter()]
        X = svc._frame([recs[i % len(recs)]]); t.append(time.perf_counter())
        F = pipe.named_steps["features"].transform(X); t.append(time.perf_counter())
        P = pipe.named_steps["preprocess"].transform(F); t.append(time.perf_counter())
        pipe.named_steps["model"].predict_proba(P); t.append(time.perf_counter())
        for k, a, b in zip(steps, t[:-1], t[1:]):
            steps[k].append((b - a) * 1000)
    res["model_only_breakdown_ms_p50"] = {k: round(float(np.median(v)), 2) for k, v in steps.items()}

    # 2) + 3) API
    proc = start_server(1)
    try:
        res["api_sequential_ms"], seq_lat = sequential(recs, args.requests)
        res["api_load_1_worker"] = [asyncio.run(_load(recs, args.requests, c)) for c in (8, 32)]
    finally:
        proc.terminate(); proc.wait()
    proc = start_server(2)
    try:
        res["api_load_2_workers"] = [asyncio.run(_load(recs, args.requests, c)) for c in (8, 32)]
    finally:
        proc.terminate(); proc.wait()

    # 4) batch
    res["batch_cli"] = batch_throughput()
    json.dump(res, open(REPORT_DIR / "benchmark.json", "w"), indent=2)

    # latency distribution figure (sequential API vs model-only)
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    for data, col, lab in ((lat, PALETTE[2], "model only (in-process)"), (seq_lat, PALETTE[0], "API end-to-end (HTTP)")):
        xs = np.sort(data)
        ax.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, lw=2, label=lab)
    s = res["api_sequential_ms"]
    for q in ("p50", "p95", "p99"):
        ax.axvline(s[q], color=NEUTRAL, lw=0.8, ls=":")
        ax.text(s[q], 0.03, f" {q}", fontsize=7, color="#52514e", rotation=90, va="bottom")
    ax.set_xscale("log"); ax.set_xlabel("Latency per request (ms, log scale)"); ax.set_ylabel("Cumulative share")
    ax.set_title(f"Latency CDF ({args.requests} sequential requests)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "latency_cdf.png"); plt.close(fig)

    print(json.dumps({k: v for k, v in res.items() if k != "environment"}, indent=1))


if __name__ == "__main__":
    main()
