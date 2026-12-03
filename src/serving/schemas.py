"""
schemas.py
----------
Input/output contracts for the online API, plus the SAME bounds reused by the batch CLI.

FIELD_SPECS is the single source of truth: (python type, min, max, required).
  * required fields: the core academic + financial signals; without them a prediction
    would be mostly imputation, so the request is rejected (HTTP 422).
  * optional fields: may be omitted or null -> imputed inside the model Pipeline
    (median / most-frequent fitted on train) and reported back in `warnings`.
Bounds are physical/plausibility limits (wider than the training range). Values that
are plausible but outside the TRAINING range are accepted, clipped by the Pipeline,
and flagged in `warnings`.
"""
from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

FIELD_SPECS = {
    # categorical codes (nominal; unseen codes are allowed -> mapped to "infrequent" bucket)
    "marital_status": (int, 1, 99, False),
    "application_mode": (int, 1, 99, False),
    "course": (int, 1, 99999, True),
    "previous_qualification": (int, 1, 99, False),
    "nationality": (int, 1, 999, False),
    "mothers_qualification": (int, 1, 99, False),
    "fathers_qualification": (int, 1, 99, False),
    "mothers_occupation": (int, 0, 999, False),
    "fathers_occupation": (int, 0, 999, False),
    # binary flags
    "daytime_evening_attendance": (int, 0, 1, False),
    "displaced": (int, 0, 1, False),
    "educational_special_needs": (int, 0, 1, False),
    "debtor": (int, 0, 1, False),
    "tuition_fees_up_to_date": (int, 0, 1, True),
    "gender": (int, 0, 1, False),
    "scholarship_holder": (int, 0, 1, False),
    "international": (int, 0, 1, False),
    # numeric
    "application_order": (int, 0, 9, False),
    "previous_qualification_grade": (float, 0, 200, False),
    "admission_grade": (float, 0, 200, False),
    "age_at_enrollment": (int, 15, 90, True),
    "curricular_units_1st_sem_credited": (int, 0, 60, False),
    "curricular_units_1st_sem_enrolled": (int, 0, 60, True),
    "curricular_units_1st_sem_evaluations": (int, 0, 100, False),
    "curricular_units_1st_sem_approved": (int, 0, 60, True),
    "curricular_units_1st_sem_grade": (float, 0, 20, False),
    "curricular_units_1st_sem_without_evaluations": (int, 0, 60, False),
    "curricular_units_2nd_sem_credited": (int, 0, 60, False),
    "curricular_units_2nd_sem_enrolled": (int, 0, 60, True),
    "curricular_units_2nd_sem_evaluations": (int, 0, 100, False),
    "curricular_units_2nd_sem_approved": (int, 0, 60, True),
    "curricular_units_2nd_sem_grade": (float, 0, 20, False),
    "curricular_units_2nd_sem_without_evaluations": (int, 0, 60, False),
    "unemployment_rate": (float, 0, 50, False),
    "inflation_rate": (float, -20, 50, False),
    "gdp": (float, -30, 30, False),
}
REQUIRED_FIELDS = [k for k, v in FIELD_SPECS.items() if v[3]]


class _StrictBase(BaseModel):
    # extra="forbid": unknown keys are an error (catches typos like "agee_at_enrollment")
    # type checks: "twenty" or 20.7 for an integer field -> 422 instead of silent coercion
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @model_validator(mode="after")
    def approved_not_above_enrolled(self):
        for s in ("1st", "2nd"):
            a = getattr(self, f"curricular_units_{s}_sem_approved")
            e = getattr(self, f"curricular_units_{s}_sem_enrolled")
            if a is not None and e is not None and a > e:
                raise ValueError(f"curricular_units_{s}_sem_approved ({a}) cannot exceed enrolled ({e})")
        return self


def _field(py_type, lo, hi, required):
    if required:
        return (py_type, Field(..., ge=lo, le=hi))
    return (Optional[py_type], Field(None, ge=lo, le=hi))


StudentRecord = create_model(
    "StudentRecord", __base__=_StrictBase,
    student_id=(str, Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_\-]+$")),
    **{name: _field(*spec) for name, spec in FIELD_SPECS.items()},
)


class PredictionResponse(BaseModel):
    student_id: str
    dropout_probability: float = Field(..., ge=0, le=1)
    predicted_label: Literal[0, 1]
    risk_band: Literal["low", "medium", "high"]
    decision_threshold: float
    model_version: str
    source: Literal["model", "fallback_heuristic", "fallback_prior"]
    warnings: List[str] = []
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: Optional[str]
    uptime_s: float


class ErrorResponse(BaseModel):
    error: str
    detail: list | str
    request_id: str
