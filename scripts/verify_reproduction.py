"""
verify_reproduction.py
----------------------
Compares a rerun (runs/<timestamp>/) with the SUBMITTED evidence in reports/ and artifacts/
(the files the PDF report cites).

Two kinds of numbers, checked differently:
  1. Deterministic (data split, leakage audit, model selection, thresholds, every test metric,
     model version, batch predictions, drift PSI/KS, robustness outcomes)
     -> must be IDENTICAL (tolerance 0.0002, below the 3-decimal precision printed in the PDF).
  2. Hardware-dependent (latency in ms, requests/s, rows/s)
     -> can never be identical on another machine or even another minute; instead the rerun must
        still MEET the production requirements stated in the report (p95 <= 100 ms, 0 errors,
        100k-row batch <= 60 s). Both values are printed side by side.

Run:  python -m scripts.verify_reproduction runs/<timestamp>
Exit code 0 = reproduction confirmed, 1 = a deterministic number differs or a requirement fails.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOL = 2e-4
VOLATILE = {"generated_utc", "created_utc", "train_seconds", "scored_at_utc", "timing_s",
            "throughput_rows_per_s", "run_id", "output", "input", "latency_ms"}


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _diff(a, b, path=""):
    """Yield paths where a and b differ (numbers compared with tolerance)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                yield f"{path}.{k} (missing on one side)"
            else:
                yield from _diff(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield f"{path} (length {len(a)} vs {len(b)})"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from _diff(x, y, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(float(a) - float(b)) > TOL:
            yield f"{path}: {a} vs {b}"
    elif a != b:
        yield f"{path}: {a!r} vs {b!r}"


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    run = Path(sys.argv[1])
    run = run if run.is_absolute() else ROOT / run
    sub_r, run_r = ROOT / "reports", run / "reports"
    ok = True
    record = {"rerun_folder": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run),
              "deterministic": [], "performance": []}
    print(f"\nComparing rerun  {run.relative_to(ROOT) if run.is_relative_to(ROOT) else run}\n"
          f"with submitted   reports/ + artifacts/ (cited in the PDF)\n")
    print("1) DETERMINISTIC RESULTS - must be identical")
    checks = [("Data split manifest", "reports/split_manifest.json"),
              ("Leakage audit", "reports/leakage_audit.json"),
              ("Model selection + threshold", "reports/model_selection.json"),
              ("Test-set metrics, CIs, slices, sensitivity", "reports/test_metrics.json"),
              ("Robustness outcomes", "reports/robustness.json"),
              ("Drift: stable batch", "reports/drift_stable.json"),
              ("Drift: economic-shock batch", "reports/drift_drifted.json"),
              ("Drift: data-quality incident", "reports/drift_quality_incident.json"),
              ("Model metadata (version, threshold, ...)", "artifacts/model_metadata.json"),
              ("Batch run summary (counts, flag rate)", "outputs/predictions_run_summary.json")]
    for label, rel in checks:
        a_p, b_p = ROOT / rel, run / rel
        if not b_p.exists():
            print(f"   [MISSING] {label:<46} {rel} not produced by the rerun"); ok = False; continue
        a, b = _strip(json.load(open(a_p))), _strip(json.load(open(b_p)))
        diffs = list(_diff(a, b))
        print(f"   [{'IDENTICAL' if not diffs else 'DIFFERENT'}] {label}")
        record["deterministic"].append({"check": label, "identical": not diffs})
        for d in diffs[:5]:
            print(f"        {d}")
        ok &= not diffs
    pa = pd.read_csv(ROOT / "outputs" / "predictions.csv").drop(columns=["scored_at_utc"])
    pb = pd.read_csv(run / "outputs" / "predictions.csv").drop(columns=["scored_at_utc"])
    same = pa.shape == pb.shape and (pa.drop(columns="dropout_probability").equals(pb.drop(columns="dropout_probability"))) \
        and (pa.dropout_probability - pb.dropout_probability).abs().max() <= TOL
    print(f"   [{'IDENTICAL' if same else 'DIFFERENT'}] Batch predictions for all {len(pa)} unseen students")
    ok &= same
    record["deterministic"].append({"check": f"Batch predictions ({len(pa)} students)", "identical": bool(same)})
    ver = json.load(open(run / "artifacts" / "model_metadata.json"))["model_version"]
    print(f"   Model version (both): {ver}")

    print("\n2) HARDWARE-DEPENDENT RESULTS - cannot be identical; must still meet the stated requirements")
    sa, sb = json.load(open(sub_r / "benchmark.json")), json.load(open(run_r / "benchmark.json"))
    rows = [("API p50 (ms)", sa["api_sequential_ms"]["p50"], sb["api_sequential_ms"]["p50"], None),
            ("API p95 (ms)  [requirement <= 100]", sa["api_sequential_ms"]["p95"], sb["api_sequential_ms"]["p95"], sb["api_sequential_ms"]["p95"] <= 100),
            ("API p99 (ms)", sa["api_sequential_ms"]["p99"], sb["api_sequential_ms"]["p99"], None),
            ("API error rate  [requirement = 0]", sa["api_sequential_ms"]["error_rate"], sb["api_sequential_ms"]["error_rate"], sb["api_sequential_ms"]["error_rate"] == 0),
            ("Batch 100k rows total (s)  [requirement <= 60]", sa["batch_cli"][-1]["total"], sb["batch_cli"][-1]["total"], sb["batch_cli"][-1]["total"] <= 60),
            ("Batch scoring (rows/s)", sa["batch_cli"][-1]["scoring_only"], sb["batch_cli"][-1]["scoring_only"], None)]
    print(f"   {'metric':<50}{'submitted':>12}{'this rerun':>12}   status")
    for name, a, b, passed in rows:
        status = "" if passed is None else ("PASS" if passed else "FAIL")
        ok &= passed is not False
        print(f"   {name:<50}{a:>12}{b:>12}   {status}")
        record["performance"].append({"metric": name, "submitted": a, "rerun": b, "status": status})
    print(f"   (submitted on: {sa['environment']['cpu_count']} vCPU, Python {sa['environment']['python']}; "
          f"rerun on: {sb['environment']['cpu_count']} vCPU, Python {sb['environment']['python']})")

    record.update({"model_version": ver, "confirmed": bool(ok),
                   "rerun_environment": sb["environment"], "submitted_environment": sa["environment"]})
    json.dump(record, open(run_r / "reproduction_check.json", "w"), indent=2)
    print("\nRESULT:", "REPRODUCTION CONFIRMED - every deterministic number matches the PDF and all "
          "performance requirements are met." if ok else "MISMATCH - see lines above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
