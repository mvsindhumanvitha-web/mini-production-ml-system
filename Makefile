# Every target that GENERATES results writes to runs/manual/ so the submitted evidence
# (reports/, artifacts/, outputs/ - cited in the PDF) is never overwritten.
RUN := runs/manual
.PHONY: install all verify test serve batch data train evaluate robustness benchmark drift
install:    ; pip install -r requirements.txt
all:        ; bash scripts/reproduce.sh
verify:     ; python -m scripts.verify_reproduction $(RUN)
test:       ; python -m pytest -q
serve:      ; uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
batch:      ; MLME_RUN_DIR=$(RUN) python -m src.serving.predict_batch --input data/inference/unseen_students.csv --output $(RUN)/outputs/predictions.csv
data:       ; MLME_RUN_DIR=$(RUN) python -m src.data_pipeline
train:      ; MLME_RUN_DIR=$(RUN) python -m src.train
evaluate:   ; MLME_RUN_DIR=$(RUN) python -m src.evaluate
robustness: ; MLME_RUN_DIR=$(RUN) python -m scripts.robustness_check
benchmark:  ; MLME_RUN_DIR=$(RUN) python -m src.serving.benchmark
drift:      ; MLME_RUN_DIR=$(RUN) python -m src.monitoring.simulate_batches && for b in stable drifted quality_incident; do MLME_RUN_DIR=$(RUN) python -m src.monitoring.drift --batch data/monitoring/batch_$$b.csv --name $$b; done && MLME_RUN_DIR=$(RUN) python -m scripts.monitoring_figure
