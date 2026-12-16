import json
from pathlib import Path

import pytest

from ssvqa.data import load_questions, write_predictions

TEST = Path(__file__).resolve().parents[1] / "data" / "test_GT.json"


@pytest.mark.skipif(not TEST.exists(), reason="run scripts/fetch_data.sh first")
def test_roundtrip_strips_answers(tmp_path):
    qs = load_questions(TEST)
    assert len(qs) == 700
    preds = {q.key: q.option_ids[0] for q in qs}
    out = tmp_path / "p.json"
    write_predictions(TEST, preds, out)
    doc = json.loads(out.read_text())
    qq = [q for s in doc["data"] for q in s["streaming_vqa"]]
    assert all("correct_option_id" not in q and q["prediction"] for q in qq)
