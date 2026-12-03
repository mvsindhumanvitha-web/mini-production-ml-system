import pandas as pd

from src.config import INFERENCE_DIR
from src.serving import predict_batch


def test_batch_scores_with_ids(tmp_path, record):
    src = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").head(50)
    inp = tmp_path / "in.csv"
    src.to_csv(inp, index=False)
    code = predict_batch.main(["--input", str(inp), "--output", str(tmp_path / "out.csv")])
    out = pd.read_csv(tmp_path / "out.csv")
    assert code == 0 and list(out.student_id) == list(src.student_id)
    assert out.dropout_probability.between(0, 1).all()


def test_batch_rejects_bad_rows(tmp_path, record):
    src = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").head(20)
    src.loc[0, "age_at_enrollment"] = -1
    inp = tmp_path / "in.csv"
    src.to_csv(inp, index=False)
    code = predict_batch.main(["--input", str(inp), "--output", str(tmp_path / "out.csv")])
    assert code == 1 and len(pd.read_csv(tmp_path / "out_rejects.csv")) == 1


def test_batch_missing_required_column_aborts(tmp_path, record):
    src = pd.read_csv(INFERENCE_DIR / "unseen_students.csv").head(5).drop(columns=["course"])
    inp = tmp_path / "in.csv"
    src.to_csv(inp, index=False)
    assert predict_batch.main(["--input", str(inp), "--output", str(tmp_path / "out.csv")]) == 2
