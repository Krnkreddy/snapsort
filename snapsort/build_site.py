"""Collect everything the static website needs into docs/data.

    python -m snapsort.build_site

The 600 sample photos are a random draw from the test set (seeded, not
hand-picked). The error sheet holds every test photo ResNet-18 got wrong.
"""
import json

import numpy as np
from PIL import Image

from . import CLASSES
from .data import ROOT, SEED, load_split
from .evaluate import softmax
from .train import ARTIFACTS, RESULTS

OUT = ROOT / "docs" / "data"
COLS = 30


def sheet(images, path):
    rows = -(-len(images) // COLS)
    canvas = np.zeros((rows * 32, COLS * 32, 3), np.uint8)
    for i, im in enumerate(images):
        r, c = divmod(i, COLS)
        canvas[r * 32:r * 32 + 32, c * 32:c * 32 + 32] = im.transpose(1, 2, 0)
    Image.fromarray(canvas).save(path, optimize=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    export = json.loads((RESULTS / "export.json").read_text())
    x, y = load_split("test")
    saved = np.load(RESULTS / "test_predictions.npz")

    def r(v, n=7):
        return None if v is None else round(v, n)

    models = {}
    for name, m in metrics["models"].items():
        models[name] = dict(
            params=m["params"], best_epoch=m["best_epoch"], test_acc=m["test_acc"], ci=[r(v) for v in m["test_acc_ci95"]],
            web_acc=export[name]["test_acc"], mb=export[name]["mb"], temperature=m["temperature"],
            confusion=m["confusion"], per_class=m["per_class"], auto_accept=m["auto_accept"],
            threshold_curve=[{k: r(v) for k, v in row.items()} for row in m["threshold_curve"]],
            history=[dict(epoch=h["epoch"], train_acc=r(h["train_acc"]), val_acc=r(h["val_acc"])) for h in m["history"]])

    # Samples use the exported model's own outputs, so they match what the page computes.
    p = softmax(np.load(ARTIFACTS / "resnet18_onnx_logits.npy"), metrics["models"]["resnet18"]["temperature"])
    ids = np.sort(np.random.default_rng(SEED).choice(len(y), 600, replace=False))
    sheet(x[ids], OUT / "samples.png")
    wrong = np.flatnonzero(saved["resnet18"] != y)
    sheet(x[wrong], OUT / "errors.png")
    (OUT / "site.json").write_text(json.dumps(dict(
        classes=CLASSES, models=models,
        samples=dict(cols=COLS, index=ids.tolist(), y=y[ids].tolist(), pred=p[ids].argmax(1).tolist(),
                     conf=[r(float(v), 4) for v in p[ids].max(1)]),
        errors=dict(cols=COLS, y=y[wrong].tolist(), pred=saved["resnet18"][wrong].tolist(),
                    conf=[r(float(v), 4) for v in saved["resnet18_conf"][wrong]])), separators=(",", ":"), allow_nan=False))
    print(f"docs/data ready: {len(ids)} samples, {len(wrong)} errors")


if __name__ == "__main__":
    main()
