"""Checks on the published artefacts: split hygiene and number consistency."""
import json

import numpy as np
import pytest

from snapsort.data import DATA, ROOT, load_split
from snapsort.export import SITE_MODELS, onnx_logits

METRICS = json.loads((ROOT / "results" / "metrics.json").read_text())
EXPORT = json.loads((ROOT / "results" / "export.json").read_text())
SITE = json.loads((ROOT / "docs" / "data" / "site.json").read_text())
needs_data = pytest.mark.skipif(not (DATA / "cifar10.npz").exists(), reason="dataset not downloaded")


@pytest.mark.parametrize("name", ["ann", "cnn", "resnet18"])
def test_confusion_matrix_matches_accuracy(name):
    m = METRICS["models"][name]
    cm = np.array(m["confusion"])
    assert cm.sum() == 10000 and (cm.sum(1) == 1000).all()
    assert np.trace(cm) / 10000 == pytest.approx(m["test_acc"])


def test_best_epoch_was_chosen_on_validation():
    for m in METRICS["models"].values():
        assert m["val_acc"] == pytest.approx(max(h["val_acc"] for h in m["history"]))


def test_site_uses_the_measured_numbers():
    for name, m in SITE["models"].items():
        assert m["test_acc"] == METRICS["models"][name]["test_acc"]
        assert m["web_acc"] == EXPORT[name]["test_acc"]


def test_compression_costs_under_one_point():
    assert METRICS["models"]["resnet18"]["test_acc"] - EXPORT["resnet18"]["test_acc"] < 0.01


@needs_data
def test_splits_are_balanced_and_disjoint():
    (xt, yt), (xv, yv) = load_split("train"), load_split("val")
    assert len(yt) == 45000 and (np.bincount(yv) == 500).all()
    train = {im.tobytes() for im in xt}
    assert sum(im.tobytes() in train for im in xv) == 0


@needs_data
def test_browser_model_reproduces_site_predictions():
    x, _ = load_split("test")
    s = SITE["samples"]
    pred = onnx_logits(SITE_MODELS / "resnet18.onnx", x[s["index"]]).argmax(1)
    assert pred.tolist() == s["pred"]
