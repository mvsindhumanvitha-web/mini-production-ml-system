#!/usr/bin/env bash
# End-to-end reproduction: data -> model -> evaluation -> tests -> serving checks -> profiling -> monitoring
#
#   bash scripts/reproduce.sh                              # SAFE default: writes everything to runs/<timestamp>/
#                                                          # and then verifies it against the submitted evidence
#   bash scripts/reproduce.sh --update-submitted-evidence  # author only: regenerate reports/ + artifacts/ in place
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${1:-}" == "--update-submitted-evidence" ]]; then
  export MLME_RUN_DIR=""
  OUT="."
  echo ">>> Regenerating the SUBMITTED evidence in reports/ and artifacts/ (the PDF must be rebuilt afterwards)"
else
  export MLME_RUN_DIR="runs/$(date -u +%Y%m%dT%H%M%SZ)"
  OUT="$MLME_RUN_DIR"
  echo ">>> Rerun output folder: $OUT  (submitted evidence in reports/ and artifacts/ is NOT touched)"
fi

python -m src.data_pipeline                     # ingest, validate, stratified split, leakage audit
python -m src.train                             # baselines + candidates, threshold, artifacts
python -m src.evaluate                          # one-time test evaluation + figures
python -m pytest -q                             # 22 unit/integration tests (against the freshly trained model)
python -m src.serving.predict_batch --input data/inference/unseen_students.csv --output "$OUT/outputs/predictions.csv"
python -m scripts.robustness_check              # edge cases against API + batch CLI
python -m src.serving.benchmark                 # p50/p95/p99 latency + batch throughput
python -m src.monitoring.simulate_batches
for b in stable drifted quality_incident; do
  python -m src.monitoring.drift --batch data/monitoring/batch_$b.csv --name $b
done
python -m scripts.monitoring_figure

if [[ -n "$MLME_RUN_DIR" ]]; then
  python -m scripts.verify_reproduction "$MLME_RUN_DIR"
fi
echo "Done. Results in $OUT/reports/"
