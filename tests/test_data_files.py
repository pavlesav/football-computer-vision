"""The tracked ground-truth files are well formed and match the README."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = sorted((ROOT / "data" / "golden_events").glob("*.json"))


def test_six_golden_segments_files_are_present():
    assert len(GOLDEN) == 6


@pytest.mark.parametrize("path", GOLDEN, ids=lambda p: p.stem)
def test_golden_file_schema(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["period"] in (1, 2)
    for seg in doc["segments"]:
        assert seg["f_start"] < seg["f_end"]
        for p in seg["passes"]:
            assert seg["f_start"] <= p["kick"] <= seg["f_end"]
            assert p["outcome"] in {"complete", "incomplete", "interception", "contested", "out"}


def test_detection_labels_match_the_documented_split():
    labels = ROOT / "data" / "object_detection" / "labels"
    assert len(list((labels / "train").glob("*.txt"))) == 822
    assert len(list((labels / "val").glob("*.txt"))) == 149
