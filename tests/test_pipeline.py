"""Fast checks that need neither the dataset nor trained weights."""
import numpy as np
import pytest
import torch

from snapsort.evaluate import at_threshold, ece, fit_temperature, pick_threshold, softmax, threshold_curve
from snapsort.models import build
from snapsort.train import augment, to_float


@pytest.mark.parametrize("name", ["ann", "cnn", "resnet18"])
def test_output_shape(name):
    model = build(name, size=64).eval()
    with torch.inference_mode():
        assert model(torch.rand(2, 3, 32, 32)).shape == (2, 10)


@pytest.mark.parametrize("name", ["cnn", "resnet18"])
def test_heatmap_averages_to_the_class_score(name):
    model = build(name, size=64).eval()
    with torch.inference_mode():
        x = torch.rand(2, 3, 32, 32)
        logits, cam = model.forward_with_cam(x)
        assert torch.allclose(cam.mean(dim=(2, 3)) + model.fc.bias, logits, atol=1e-4)
        assert torch.allclose(model(x), logits, atol=1e-5)


def test_augment_keeps_shape_and_range():
    x = to_float(np.random.default_rng(0).integers(0, 256, (16, 3, 32, 32), dtype=np.uint8))
    out = augment(x)
    assert out.shape == x.shape and out.min() >= 0 and out.max() <= 1


def test_augment_keeps_channels_apart():
    x = torch.stack([torch.full((32, 32), v) for v in (0.1, 0.5, 0.9)])[None]
    assert torch.allclose(augment(x), x)


def test_temperature_softens_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 10, 4000)
    z = rng.normal(size=(4000, 10))
    z[np.arange(4000), y] += 2
    # For unit noise and a +2 signal the ideal scores are exactly 2z, so 4z is twice too confident.
    t = fit_temperature(z * 4, y)
    assert t == pytest.approx(2, rel=0.1)
    assert ece(softmax(z * 4, t), y) < ece(softmax(z * 4), y)


def test_threshold_maths():
    p = np.array([[.9, .1], [.6, .4], [.2, .8], [.55, .45]])
    y = np.array([0, 1, 1, 0])
    assert at_threshold(p, y, 0.7) == dict(threshold=0.7, coverage=0.5, accuracy=1.0)
    curve = threshold_curve(p, y)
    assert curve[0]["coverage"] == 1 and curve[0]["accuracy"] == 0.75
    assert pick_threshold(p, y) == pytest.approx(0.61)
