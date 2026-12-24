"""Export a checkpoint to ONNX, quantize it to INT8, and measure the trade-off.

    python -m unmask.export runs/face/best.pt --out models/face

Produces model.onnx (FP32), model.int8.onnx and benchmark.json with file
sizes, CPU latency and the largest probability change between the two.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .model import CLIPDetector


class _Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return self.m(x)


def export(model: CLIPDetector, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    s = model.spec.image_size
    path = out / "model.onnx"
    dummy = torch.rand(1, 3, s, s)
    torch.onnx.export(
        _Wrapper(model.eval()),
        (dummy,),
        str(path),
        input_names=["image"],
        output_names=["logit"],
        dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return path


def quantize(fp32: Path) -> Path:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    q = fp32.with_name("model.int8.onnx")
    quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8)
    return q


def latency_ms(path: Path, size: int, runs: int = 20) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 3, size, size).astype(np.float32)
    for _ in range(3):
        sess.run(None, {"image": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"image": x})
    return (time.perf_counter() - t0) * 1000 / runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=32)
    args = ap.parse_args(argv)

    import onnxruntime as ort

    model = CLIPDetector.load(args.checkpoint)
    out = Path(args.out)
    fp32 = export(model, out)
    int8 = quantize(fp32)
    s = model.spec.image_size
    x = np.random.rand(args.samples, 3, s, s).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    got = ort.InferenceSession(str(int8)).run(None, {"image": x})[0]
    t = model.spec.temperature

    def sig(z):
        return 1 / (1 + np.exp(-z / t))

    report = {
        "fp32_mb": round(fp32.stat().st_size / 2**20, 1),
        "int8_mb": round(int8.stat().st_size / 2**20, 1),
        "fp32_latency_ms": round(latency_ms(fp32, s), 1),
        "int8_latency_ms": round(latency_ms(int8, s), 1),
        "max_probability_change": round(float(np.abs(sig(ref) - sig(got)).max()), 4),
        "note": "Latency on 1 image, CPU, onnxruntime. Probability change measured on random inputs; "
        "re-run evaluate.py with the INT8 model for accuracy on real data.",
    }
    (out / "benchmark.json").write_text(json.dumps(report, indent=2))
    (out / "spec.json").write_text(json.dumps(vars(model.spec), indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
