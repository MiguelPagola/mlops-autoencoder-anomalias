"""Tests del quality gate."""
from aeops.quality import check

GATE = {"min_image_auroc": 0.8, "min_f1": 0.6}


def test_good_model_passes():
    assert check({"test_image_auroc": 0.9, "test_f1": 0.7}, GATE) == []


def test_bad_model_is_rejected():
    failures = check({"test_image_auroc": 0.7, "test_f1": 0.7}, GATE)
    assert len(failures) == 1 and "test_image_auroc" in failures[0]


def test_missing_metric_is_rejected():
    assert check({"test_image_auroc": 0.9}, GATE)
