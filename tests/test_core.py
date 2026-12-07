import pytest

from src.drift import class_mix, ks
from src.qa_rules import evaluate, flags, iou, match


def box(x1=0, y1=0, x2=20, y2=20, cls=0, confidence=0.4):
    return dict(x1=x1, y1=y1, x2=x2, y2=y2, cls=cls, confidence=confidence)


def test_iou_and_class_aware_one_to_one_matching():
    assert iou(box(), box(10, 0, 30, 20)) == pytest.approx(1 / 3)
    assert iou(box(), box(20, 0, 40, 20)) == 0
    assert iou(box(0, 0, 0, 0), box(0, 0, 0, 0)) == 0
    predictions = [box(), box(confidence=0.8), box(cls=1, confidence=0.9)]
    assert match(predictions, [box()]) == {1: 0}


def test_flag_reasons_and_clean_detection():
    small = box(0, 10, 2, 12, confidence=0.05)
    assert set(flags(small, [{**small, "cls": 2}], False, 100, 100)) == {
        "low confidence", "resolution disagreement", "class conflict", "tiny box", "edge-cut box"
    }
    assert flags(box(20, 20, 60, 60, confidence=0.10), [], True, 100, 100) == []


def test_review_budget_counts_misses_only_in_denominator():
    rows = [
        dict(id=i, image_id=i, score=10-i, confidence=0.4, fp=i < 2, reasons=["low confidence"])
        for i in range(10)
    ]
    summary = evaluate(rows, {0: 1, 20: 2}, 11)
    point = summary["curve"][15]
    assert point["reviewed"] == 2
    assert point["fp_recall"] == 1
    assert point["random_fp_recall"] == 0.2
    assert point["all_error_recall"] == 0.4
    assert summary["misses_on_flagged_images"] == 1


def test_drift_controls_and_insufficient_data():
    import numpy as np

    assert ks(list(range(50)), list(range(50)))["alert"] is False
    assert ks(list(range(50)), list(range(100, 150)))["alert"] is True
    assert ks([0] * 120 + [1] * 80, [0] * 80 + [1] * 120)["alert"] is True
    assert ks([], [1] * 30)["alert"] is None
    a = np.tile([1, 0, 0, 0], (40, 1))
    b = np.tile([0, 1, 0, 0], (40, 1))
    assert class_mix(a, a)["alert"] is False
    assert class_mix(a, b)["alert"] is True
