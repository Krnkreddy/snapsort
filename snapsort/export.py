"""Step 8: export the trained models to ONNX for the browser demo.

    python -m snapsort.export

ResNet-18 is quantised to 8-bit so the page downloads about 11 MB instead of
45 MB. The exported files are re-scored on all 10,000 test images, so the
accuracy shown on the website is the accuracy of the files it actually runs.
"""
import json
import os

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch import nn

from .data import ROOT, load_split
from .train import ARTIFACTS, RESULTS, load_model

SITE_MODELS = ROOT / "docs" / "models"


class WithCam(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.forward_with_cam(x)


class Images(CalibrationDataReader):
    def __init__(self, x):
        self.batches = iter([{"image": x[i:i + 16].astype(np.float32) / 255} for i in range(0, len(x), 16)])

    def get_next(self):
        return next(self.batches, None)


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def onnx_logits(path, x, batch=200):
    s = session(path)
    return np.concatenate([s.run(["logits"], {"image": x[i:i + batch].astype(np.float32) / 255})[0]
                           for i in range(0, len(x), batch)])


def main():
    SITE_MODELS.mkdir(parents=True, exist_ok=True)
    x_test, y_test = load_split("test")
    report = {}
    for name in ("ann", "cnn", "resnet18"):
        model, _ = load_model(name)
        has_cam = name != "ann"
        raw = ARTIFACTS / f"{name}.onnx"
        outputs = ["logits", "cam"] if has_cam else ["logits"]
        torch.onnx.export(
            WithCam(model).eval() if has_cam else model, (torch.zeros(1, 3, 32, 32),), str(raw),
            input_names=["image"], output_names=outputs, opset_version=17, dynamo=False,
            dynamic_axes={k: {0: "batch"} for k in ["image", *outputs]})
        final = SITE_MODELS / f"{name}.onnx"
        if name == "resnet18":
            prepped = ARTIFACTS / "resnet18.prep.onnx"
            quant_pre_process(str(raw), str(prepped))
            calib, _ = load_split("train")
            quantize_static(
                str(prepped), str(final), Images(calib[:512]), quant_format=QuantFormat.QDQ,
                per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax,
                op_types_to_quantize=["Conv", "Add", "MaxPool", "Relu"],
                extra_options={"ActivationSymmetric": False})
        else:
            final.write_bytes(raw.read_bytes())
        z = onnx_logits(final, x_test)
        report[name] = dict(file=final.name, mb=round(final.stat().st_size / 1e6, 2),
                            original_mb=round(raw.stat().st_size / 1e6, 2),
                            test_acc=float((z.argmax(1) == y_test).mean()))
        print(name, report[name], flush=True)
        np.save(ARTIFACTS / f"{name}_onnx_logits.npy", z)
    (RESULTS / "export.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
