import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import INFERENCE_DIR, MODEL_PATH  # noqa: E402


@pytest.fixture(scope="session")
def record():
    if not MODEL_PATH.exists():
        pytest.skip("run `python -m src.data_pipeline && python -m src.train` first")
    r = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").iloc[0].to_dict()
    return {k: (v if k == "student_id" else (int(v) if float(v).is_integer() else float(v))) for k, v in r.items()}
