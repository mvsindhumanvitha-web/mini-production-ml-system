"""
config.py
---------
Single place for paths, feature groups, split ratios and business-cost settings.
Every other module imports from here so that training, serving, batch scoring and
monitoring all agree on the same column lists (one defence against training-serving skew).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------- paths ----------
RAW_DATA = ROOT / "data" / "raw" / "students_dropout_academic_success.csv"
SPLIT_DIR = ROOT / "data" / "splits"          # deterministic (seeded), safe to regenerate
INFERENCE_DIR = ROOT / "data" / "inference"

# SUBMITTED EVIDENCE vs RERUNS
# artifacts/, reports/, logs/, outputs/ in the repo root are the frozen evidence cited in the
# PDF report. A rerun sets MLME_RUN_DIR (scripts/reproduce.sh does this automatically), so every
# generated file goes to runs/<timestamp>/... and the submitted evidence is never overwritten.
# scripts/verify_reproduction.py then compares the rerun against the submitted evidence.
_RUN = os.environ.get("MLME_RUN_DIR", "").strip()
OUT_ROOT = (Path(_RUN) if Path(_RUN).is_absolute() else ROOT / _RUN) if _RUN else ROOT
ARTIFACT_DIR = OUT_ROOT / "artifacts"
REPORT_DIR = OUT_ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
LOG_DIR = OUT_ROOT / "logs"
OUTPUT_DIR = OUT_ROOT / "outputs"
SUBMITTED_REPORT_DIR = ROOT / "reports"        # what the PDF cites
SUBMITTED_ARTIFACT_DIR = ROOT / "artifacts"

# Deterministic model version: release number + first 8 chars of the training-data SHA-256.
# (No timestamp -> the same code + same data always produce the same version string.)
MODEL_RELEASE = "1.0.0"

MODEL_PATH = ARTIFACT_DIR / "model.joblib"
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_PROFILE_PATH = ARTIFACT_DIR / "reference_profile.json"

# ---------- reproducibility ----------
RANDOM_STATE = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# ---------- schema ----------
ID_COL = "student_id"
RAW_TARGET_COL = "target"          # Dropout / Enrolled / Graduate (3-class, original)
TARGET_COL = "dropout"             # binary label used by the model: 1 = Dropout

# Nominal codes (integers in the raw file, but the numbers carry no order)
CATEGORICAL_COLS = [
    "marital_status", "application_mode", "course", "previous_qualification",
    "nationality", "mothers_qualification", "fathers_qualification",
    "mothers_occupation", "fathers_occupation",
]
BINARY_COLS = [
    "daytime_evening_attendance", "displaced", "educational_special_needs", "debtor",
    "tuition_fees_up_to_date", "gender", "scholarship_holder", "international",
]
NUMERIC_COLS = [
    "application_order", "previous_qualification_grade", "admission_grade", "age_at_enrollment",
    "curricular_units_1st_sem_credited", "curricular_units_1st_sem_enrolled",
    "curricular_units_1st_sem_evaluations", "curricular_units_1st_sem_approved",
    "curricular_units_1st_sem_grade", "curricular_units_1st_sem_without_evaluations",
    "curricular_units_2nd_sem_credited", "curricular_units_2nd_sem_enrolled",
    "curricular_units_2nd_sem_evaluations", "curricular_units_2nd_sem_approved",
    "curricular_units_2nd_sem_grade", "curricular_units_2nd_sem_without_evaluations",
    "unemployment_rate", "inflation_rate", "gdp",
]
RAW_FEATURES = CATEGORICAL_COLS + BINARY_COLS + NUMERIC_COLS   # 36 inputs

# Engineered inside the sklearn Pipeline (src/features.py) so they are serialized with the model
ENGINEERED_COLS = [
    "approval_rate_1st_sem", "approval_rate_2nd_sem", "overall_approval_rate",
    "grade_trend", "eval_success_rate", "financial_risk_flag",
]

# ---------- business cost (used for threshold selection) ----------
# A missed dropout (FN) loses roughly a year of tuition plus the student's outcome;
# a false alarm (FP) costs about one hour of advisor outreach. Ratio 5:1 is the
# working assumption agreed for this project; sensitivity is reported in evaluate.py.
COST_FN = 5.0
COST_FP = 1.0

# Risk bands shown to advisors: low < decision threshold <= medium < HIGH_RISK_CUTOFF <= high
HIGH_RISK_CUTOFF = 0.60

# Plot colours (validated categorical palette, fixed order)
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"]
NEUTRAL = "#8a8985"
