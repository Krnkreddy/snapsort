"""Steps 5-6: train on the training split, pick the best epoch on validation.

    python -m snapsort.train --model ann
    python -m snapsort.train --model cnn
    python -m snapsort.train --model resnet18

The test set is never loaded here.
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import DATA, ROOT, SEED, load_split
from .models import build

ARTIFACTS, RESULTS = ROOT / "artifacts", ROOT / "results"
DEFAULTS = {
    "ann": dict(epochs=15, lr=1e-3, batch=128),
    "cnn": dict(epochs=12, lr=3e-3, batch=128),
    "resnet18": dict(epochs=8, lr=0.02, batch=64, optimiser="sgd", sizes=[128]),
}


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random horizontal flip plus a random shift of up to 4 pixels, per image."""
    n = len(x)
    flip = torch.rand(n) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy, dx = torch.randint(0, 9, (n,)), torch.randint(0, 9, (n,))
    rows = (dy[:, None] + torch.arange(32))[:, :, None]
    cols = (dx[:, None] + torch.arange(32))[:, None, :]
    return x.permute(0, 2, 3, 1)[torch.arange(n)[:, None, None], rows, cols].permute(0, 3, 1, 2)


def pick_device(name: str):
    """'dml' is DirectML: AMD, Intel or NVIDIA graphics on Windows (pip install --pre torch-directml)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name != "dml":
        return torch.device(name), name.upper()
    import torch_directml
    names = [torch_directml.device_name(i) for i in range(torch_directml.device_count())]
    i = max(range(len(names)), key=lambda i: "RX" in names[i] or "GeForce" in names[i])
    return torch_directml.device(i), names[i].strip("\x00 ")


def to_float(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x).float().div_(255)


@torch.no_grad()
def predict_logits(model, x: np.ndarray, batch=100) -> torch.Tensor:
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model(to_float(x[i:i + batch]).to(device)).cpu() for i in range(0, len(x), batch)])


def on_cpu(x):
    """Copy a nested state dict to the CPU so any machine can load it."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    if isinstance(x, dict):
        return {k: on_cpu(v) for k, v in x.items()}
    return [on_cpu(v) for v in x] if isinstance(x, list) else x


def load_model(name: str):
    ckpt = torch.load(ARTIFACTS / f"{name}.pt", weights_only=True)
    model = build(name, size=ckpt["size"])
    model.load_state_dict(ckpt["state"])
    return model.eval(), ckpt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=DEFAULTS, required=True)
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", choices=["auto", "cpu", "cuda", "dml"], default="auto")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    cfg = DEFAULTS[args.model]
    epochs, bs = args.epochs or cfg["epochs"], cfg["batch"]
    sizes = cfg.get("sizes", [32])
    if args.threads:
        torch.set_num_threads(args.threads)
    device, device_name = pick_device(args.device)
    # channels_last is faster on CPU and CUDA; DirectML only supports the standard layout.
    layout = torch.contiguous_format if args.device == "dml" else torch.channels_last
    torch.manual_seed(SEED)
    ARTIFACTS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    y_train, y_val = torch.from_numpy(y_train), torch.from_numpy(y_val)

    weights = None
    if args.model == "resnet18" and not args.resume:
        from torch.hub import download_url_to_file
        weights = DATA / "weights" / "resnet18-f37072fd.pth"
        if not weights.exists():
            weights.parent.mkdir(parents=True, exist_ok=True)
            download_url_to_file("https://download.pytorch.org/models/resnet18-f37072fd.pth", str(weights))
    model = build(args.model, sizes[-1], weights).to(device, memory_format=layout)
    params = sum(p.numel() for p in model.parameters())
    steps = -(-len(x_train) // bs)
    if cfg.get("optimiser") == "sgd":
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9, nesterov=True, weight_decay=5e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=5e-4, fused=device.type != "privateuseone")
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], total_steps=steps * epochs, pct_start=0.25)

    history, best, start = [], 0.0, 0
    last = ARTIFACTS / f"{args.model}.last.pt"
    if args.resume and last.exists():
        state = torch.load(last, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        history, start = state["history"], len(state["history"])
        best = max(h["val_acc"] for h in history)

    print(f"Model {args.model} | {params:,} parameters | {device_name}")
    print(f"Train {len(x_train):,} | Validation {len(x_val):,} | {epochs} epochs x {steps} steps", flush=True)
    for epoch in range(start, epochs):
        torch.manual_seed(SEED + epoch)
        model.train()
        size = sizes[min(epoch, len(sizes) - 1)]
        model.size = size
        t0, loss_sum, correct = time.time(), 0.0, 0
        order = torch.randperm(len(x_train))
        for step in range(steps):
            idx = order[step * bs:(step + 1) * bs]
            xb, yb = to_float(x_train[idx.numpy()]), y_train[idx]
            if args.model != "ann":
                xb = augment(xb)
            xb, yb = xb.contiguous(memory_format=layout).to(device), yb.to(device)
            out = model(xb)
            loss = F.cross_entropy(out, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.detach().cpu().argmax(1) == y_train[idx]).sum().item()
            if step and step % 100 == 0:
                rate = (step + 1) * bs / (time.time() - t0)
                print(f"  epoch {epoch + 1} step {step}/{steps} loss {loss.item():.3f} {rate:.0f} img/s", flush=True)
        val_logits = predict_logits(model, x_val)
        row = dict(
            epoch=epoch + 1, size=size,
            train_loss=loss_sum / len(y_train), train_acc=correct / len(y_train),
            val_loss=F.cross_entropy(val_logits, y_val).item(),
            val_acc=(val_logits.argmax(1) == y_val).float().mean().item(),
            seconds=round(time.time() - t0, 1))
        history.append(row)
        print(f"Epoch {epoch + 1:2d}/{epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f}"
              f" | val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} | {row['seconds']:.0f}s", flush=True)
        if row["val_acc"] > best:
            best = row["val_acc"]
            torch.save(dict(state=on_cpu(model.state_dict()), size=size, epoch=epoch + 1, val_acc=best),
                       ARTIFACTS / f"{args.model}.pt")
        torch.save(dict(model=on_cpu(model.state_dict()), opt=on_cpu(opt.state_dict()), sched=sched.state_dict(),
                        history=history), last)
        (RESULTS / f"{args.model}_history.json").write_text(json.dumps(
            dict(model=args.model, params=params, input_size=sizes[-1], device=device_name, history=history), indent=1))
    print(f"Best validation accuracy: {best:.4f}")


if __name__ == "__main__":
    main()
