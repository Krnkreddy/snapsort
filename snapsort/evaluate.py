"""Step 7: one final evaluation on the untouched 10,000 test images.

    python -m snapsort.evaluate

Writes results/metrics.json, which the website, slides, report and README read.
"""
import json
import time

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from . import CLASSES
from .data import load_split
from .train import RESULTS, load_model, predict_logits, to_float

MODELS = ["ann", "cnn", "resnet18"]


def softmax(z, t=1.0):
    z = z / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y, t):
    return -np.log(softmax(z, t)[np.arange(len(y)), y] + 1e-12).mean()


def fit_temperature(z, y):
    """Temperature scaling (Guo et al., 2017), fitted on validation only."""
    grid = np.linspace(0.5, 3.0, 251)
    return float(grid[np.argmin([nll(z, y, t) for t in grid])])


def ece(p, y, bins=15):
    conf, hit = p.max(1), p.argmax(1) == y
    which = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[which == b].mean() - hit[which == b].mean()) * (which == b).mean()
                     for b in range(bins) if (which == b).any()))


def threshold_curve(p, y):
    """If only predictions at or above a confidence are accepted, what happens?"""
    conf, hit = p.max(1), p.argmax(1) == y
    rows = []
    for t in np.round(np.arange(0.0, 1.0, 0.01), 2).tolist() + [0.995, 0.999]:
        keep = conf >= t
        rows.append(dict(threshold=t, coverage=float(keep.mean()),
                         accuracy=float(hit[keep].mean()) if keep.any() else None))
    return rows


def pick_threshold(p_val, y_val, target=0.99):
    """Lowest confidence cut-off whose accepted validation images are >= target accurate."""
    for row in threshold_curve(p_val, y_val):
        if row["accuracy"] is not None and row["accuracy"] >= target:
            return row["threshold"]
    return None


def at_threshold(p, y, t):
    keep = p.max(1) >= t
    return dict(threshold=t, coverage=float(keep.mean()),
                accuracy=float((p.argmax(1) == y)[keep].mean()) if keep.any() else None)


def main():
    x_val, y_val = load_split("val")
    x_test, y_test = load_split("test")
    out = dict(classes=CLASSES, n_train=45000, n_val=len(y_val), n_test=len(y_test), models={})
    preds = {}
    for name in MODELS:
        model, ckpt = load_model(name)
        z_val = predict_logits(model, x_val).numpy()
        z = predict_logits(model, x_test).numpy()
        t = fit_temperature(z_val, y_val)
        p, pred = softmax(z, t), z.argmax(1)
        preds[name], preds[name + "_conf"] = pred, p.max(1)
        one = to_float(x_test[:1])
        with torch.inference_mode():
            model(one)
            t0 = time.perf_counter()
            for _ in range(20):
                model(one)
        latency = (time.perf_counter() - t0) / 20 * 1000
        rep = classification_report(y_test, pred, target_names=CLASSES, digits=4, output_dict=True)
        acc = float((pred == y_test).mean())
        cut = pick_threshold(softmax(z_val, t), y_val)
        half = 1.96 * (acc * (1 - acc) / len(y_test)) ** 0.5
        history = json.loads((RESULTS / f"{name}_history.json").read_text())
        out["models"][name] = dict(
            params=history["params"], best_epoch=ckpt["epoch"], val_acc=ckpt["val_acc"],
            test_acc=acc, test_acc_ci95=[acc - half, acc + half],
            macro_precision=rep["macro avg"]["precision"], macro_recall=rep["macro avg"]["recall"],
            macro_f1=rep["macro avg"]["f1-score"], temperature=t,
            ece_before=ece(softmax(z), y_test), ece_after=ece(p, y_test), latency_ms=round(latency, 2),
            per_class={c: {k: rep[c][k] for k in ("precision", "recall", "f1-score")} for c in CLASSES},
            confusion=confusion_matrix(y_test, pred).tolist(),
            auto_accept=at_threshold(p, y_test, cut) if cut is not None else None,
            threshold_curve=threshold_curve(p, y_test), history=history["history"])
        print(f"\n=== {name} | test accuracy {acc:.4f} (95% CI {acc - half:.4f}-{acc + half:.4f}) ===")
        print(classification_report(y_test, pred, target_names=CLASSES, digits=4))
    (RESULTS / "metrics.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(RESULTS / "test_predictions.npz", y=y_test, **preds)


if __name__ == "__main__":
    main()
