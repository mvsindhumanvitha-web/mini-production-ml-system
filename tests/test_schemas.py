import pytest
from pydantic import ValidationError

from src.serving.schemas import REQUIRED_FIELDS, StudentRecord


def test_valid_record_passes(record):
    assert StudentRecord(**record).student_id == record["student_id"]


def test_only_required_fields_is_enough(record):
    rec = StudentRecord(**{k: record[k] for k in ["student_id"] + REQUIRED_FIELDS})
    assert rec.admission_grade is None          # optional -> imputed later by the pipeline


@pytest.mark.parametrize("field,value", [("age_at_enrollment", -5), ("age_at_enrollment", "twenty"),
                                         ("tuition_fees_up_to_date", 2), ("curricular_units_1st_sem_grade", 25.0),
                                         ("curricular_units_2nd_sem_enrolled", 6.5)])
def test_out_of_range_or_wrong_type_rejected(record, field, value):
    with pytest.raises(ValidationError):
        StudentRecord(**{**record, field: value})


def test_extra_field_rejected(record):
    with pytest.raises(ValidationError):
        StudentRecord(**{**record, "agee": 20})


def test_missing_required_rejected(record):
    with pytest.raises(ValidationError):
        StudentRecord(**{k: v for k, v in record.items() if k != "course"})


def test_approved_cannot_exceed_enrolled(record):
    with pytest.raises(ValidationError):
        StudentRecord(**{**record, "curricular_units_1st_sem_enrolled": 3, "curricular_units_1st_sem_approved": 5})
