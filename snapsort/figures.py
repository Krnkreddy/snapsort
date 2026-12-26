"""Figures for the README, slides and report, drawn from the saved results.

    python -m snapsort.figures
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from . import CLASSES
from .data import ROOT, SEED, load_split
from .evaluate import softmax
from .train import RESULTS, augment, load_model, to_float

FIG = ROOT / "results" / "figures"
INK, MUTED, GRID = "#15251f", "#55665f", "#d9e1dc"
COLOR = {"ann": "#6a4ce2", "cnn": "#e8860c", "resnet18": "#0b8064"}
LABEL = {"ann": "ANN", "cnn": "CNN", "resnet18": "ResNet-18"}
GREENS = LinearSegmentedColormap.from_list("greens", ["#ffffff", "#c0e4d6", "#5fb698", "#0b7a60", "#0b5d4b"])
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
    "axes.axisbelow": True, "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlelocation": "left",
    "axes.titleweight": "semibold", "axes.titlecolor": INK})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("saved", name, flush=True)


def show(ax, image, title=None, color=INK, size=10):
    ax.imshow(image.transpose(1, 2, 0) if image.shape[0] == 3 else image, interpolation="nearest")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=size, color=color, loc="center", fontweight="normal")


def dataset(x, y):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(5, 10, figsize=(12, 6.4))
    for c in range(10):
        for r, i in enumerate(rng.choice(np.flatnonzero(y == c), 5, replace=False)):
            show(axes[r, c], x[i], CLASSES[c] if r == 0 else None, size=12)
    fig.subplots_adjust(wspace=.06, hspace=.06)
    save(fig, "dataset")


def wall(x):
    """A square mosaic for the title slide and README header."""
    ids = np.random.default_rng(3).choice(len(x), 49, replace=False)
    big = np.zeros((7 * 72, 7 * 72, 4), np.uint8)
    for k, i in enumerate(ids):
        r, c = divmod(k, 7)
        im = x[i].transpose(1, 2, 0).repeat(2, 0).repeat(2, 1)
        big[r * 72 + 4:r * 72 + 68, c * 72 + 4:c * 72 + 68] = np.dstack([im, np.full((64, 64), 255, np.uint8)])
    plt.imsave(FIG / "wall.png", big.repeat(2, 0).repeat(2, 1))


def augmentation(x):
    torch.manual_seed(SEED)
    fig, axes = plt.subplots(3, 7, figsize=(11, 4.9))
    for r, i in enumerate((4, 7, 21)):
        show(axes[r, 0], x[i], "original" if r == 0 else None, size=12)
        for k, im in enumerate(augment(to_float(np.repeat(x[i:i + 1], 6, 0))).numpy()):
            show(axes[r, k + 1], im, "random flips and shifts" if r == 0 and k == 2 else None, size=12)
    fig.subplots_adjust(wspace=.06, hspace=.06)
    save(fig, "augmentation")


def curves(models):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True)
    for ax, (name, m) in zip(axes, models.items()):
        e = [h["epoch"] for h in m["history"]]
        ax.plot(e, [h["train_acc"] * 100 for h in m["history"]], color=MUTED, lw=2, ls=(0, (4, 2)), label="Training")
        ax.plot(e, [h["val_acc"] * 100 for h in m["history"]], color=COLOR[name], lw=2, marker="o", ms=5, label="Validation")
        ax.set_title(f"{LABEL[name]}: best validation {m['val_acc']:.1%}")
        ax.set_xlabel("Epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.legend(frameon=False, loc="lower right")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_ylim(20, 100)
    fig.tight_layout()
    save(fig, "learning_curves")


def comparison(models):
    fig, ax = plt.subplots(figsize=(8, 2.7))
    for i, (name, m) in enumerate(models.items()):
        ax.barh(i, m["test_acc"] * 100, height=.5, color=COLOR[name])
        ax.text(m["test_acc"] * 100 + 1.2, i, f"{m['test_acc']:.2%}", va="center", fontweight="semibold", color=INK)
    ax.set_yticks(range(len(models)), [f"{LABEL[n]}\n{m['params'] / 1e6:.1f}M parameters" for n, m in models.items()], color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks(range(0, 101, 20))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Accuracy on 10,000 test photos (%)")
    save(fig, "model_comparison")


def confusion(m):
    cm = np.array(m["confusion"])
    fig, ax = plt.subplots(figsize=(8, 7.4))
    ax.imshow(np.sqrt(cm), cmap=GREENS)
    for r in range(10):
        for c in range(10):
            ax.text(c, r, cm[r, c], ha="center", va="center", fontsize=10.5, color="white" if cm[r, c] > 300 else INK if cm[r, c] else "#a3b2ab")
    ax.set_xticks(range(10), CLASSES, rotation=35, ha="right", color=INK)
    ax.set_yticks(range(10), CLASSES, color=INK)
    ax.set_xlabel("Label given by the model")
    ax.set_ylabel("True label")
    ax.grid(False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "confusion_matrix")


def threshold(m):
    rows = [r for r in m["threshold_curve"] if r["accuracy"] is not None and r["threshold"] <= .99]
    cut, t = m["auto_accept"], [r["threshold"] * 100 for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    for ax, key, title in ((axes[0], "accuracy", "Accuracy of automatic labels"), (axes[1], "coverage", "Photos labelled automatically")):
        ax.plot(t, [r[key] * 100 for r in rows], color=COLOR["resnet18"], lw=2)
        ax.plot(cut["threshold"] * 100, cut[key] * 100, "o", ms=9, color=COLOR["resnet18"], mec="white", mew=2)
        ax.annotate(f"{cut[key]:.1%} at a {cut['threshold']:.0%} cut-off", (cut["threshold"] * 100, cut[key] * 100),
                    xytext=(-12, 10 if key == "accuracy" else -20), textcoords="offset points", ha="right", color=INK, fontweight="semibold")
        ax.set_title(title)
        ax.set_xlabel("Confidence cut-off (%)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    fig.tight_layout()
    save(fig, "threshold")


def explain(x, y, temperature):
    """Random correct and wrong test photos with their exact class activation maps."""
    model, _ = load_model("resnet18")
    saved = np.load(RESULTS / "test_predictions.npz")["resnet18"]
    rng = np.random.default_rng(7)
    ids = np.concatenate([rng.choice(np.flatnonzero(saved == y), 6, replace=False),
                          rng.choice(np.flatnonzero(saved != y), 6, replace=False)])
    with torch.inference_mode():
        logits, cam = model.forward_with_cam(to_float(x[ids]))
        p = softmax(logits.numpy(), temperature)
        top = p.argmax(1)
        heat = torch.nn.functional.interpolate(cam[torch.arange(12), torch.from_numpy(top)][:, None], size=(128, 128),
                                               mode="bicubic").clamp(min=0)[:, 0].numpy()
    fig, axes = plt.subplots(4, 6, figsize=(12, 9))
    for k, i in enumerate(ids):
        r, c = (k // 6) * 2, k % 6
        good = top[k] == y[i]
        title = f"{CLASSES[top[k]]} {p[k].max():.0%}" + ("" if good else f"\ntrue: {CLASSES[y[i]]}")
        show(axes[r, c], x[i], title, INK if good else "#a8292a", 11.5)
        axes[r + 1, c].imshow(x[i].transpose(1, 2, 0), extent=(0, 1, 0, 1), interpolation="nearest")
        dim = np.zeros((128, 128, 4))
        dim[..., 3] = .85 * (1 - heat[k] / max(heat[k].max(), 1e-6))
        axes[r + 1, c].imshow(dim, extent=(0, 1, 0, 1))
        axes[r + 1, c].axis("off")
    fig.subplots_adjust(wspace=.08, hspace=.34)
    save(fig, "heatmaps")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    models = json.loads((RESULTS / "metrics.json").read_text())["models"]
    x_train, y_train = load_split("train")
    x_test, y_test = load_split("test")
    dataset(x_train, y_train)
    wall(x_test)
    augmentation(x_train)
    curves(models)
    comparison(models)
    confusion(models["resnet18"])
    threshold(models["resnet18"])
    explain(x_test, y_test, models["resnet18"]["temperature"])


if __name__ == "__main__":
    main()
