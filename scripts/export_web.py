"""Build the files the browser version needs, in app/frontend/model.

    python scripts/export_web.py

  encoder.onnx  CLIP ViT-B/16 with Grad-CAM built in (weights stored in 8 bits)
  faces.onnx    YuNet face detector
  heads.json    both linear heads, their temperatures
  norms.bin     both sets of LayerNorm weights, 32-bit floats: faces, then scenes
  *_results.json

The two ONNX files are built from public weights at deploy time rather than
stored in git.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from huggingface_hub import hf_hub_download
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization.shape_inference import quant_pre_process

from unmask.faces import YUNET_FILE, YUNET_REPO
from unmask.model import CLIPDetector
from unmask.web import WebEncoder, norm_weights

ROOT = Path(__file__).resolve().parent.parent


BLOCK = 64


def store_8bit(src: Path, dst: Path) -> None:
    """Store weight matrices as int8 but keep all arithmetic in float32.

    Ordinary dynamic quantisation also rounds the activations. On this encoder
    that moved scores by about one logit, enough to change verdicts. Here each
    weight becomes Cast(int8) * scale, with one scale per 64 inputs per output;
    ONNX Runtime folds that back to float32 once, when the session starts. The
    file is a quarter of the size and scores stay within about 0.1 logit.
    """
    model = onnx.load(str(src))
    graph, inits, nodes = model.graph, [], []
    for t in graph.initializer:
        w = numpy_helper.to_array(t)
        if t.data_type != TensorProto.FLOAT or w.ndim != 2 or w.size < 10000 or w.shape[0] % BLOCK:
            inits.append(t)
            continue
        blocks = w.reshape(-1, BLOCK, w.shape[1])
        scale = np.abs(blocks).max(1, keepdims=True) / 127
        scale[scale == 0] = 1
        n = t.name
        inits += [
            numpy_helper.from_array(np.round(blocks / scale).astype(np.int8), f"{n}_q"),
            numpy_helper.from_array(scale.astype(np.float32), f"{n}_s"),
            numpy_helper.from_array(np.array(w.shape, np.int64), f"{n}_d"),
        ]
        nodes += [
            helper.make_node("Cast", [f"{n}_q"], [f"{n}_f"], to=TensorProto.FLOAT),
            helper.make_node("Mul", [f"{n}_f", f"{n}_s"], [f"{n}_b"]),
            helper.make_node("Reshape", [f"{n}_b", f"{n}_d"], [n]),
        ]
    nodes += list(graph.node)
    del graph.node[:], graph.initializer[:]
    graph.node.extend(nodes)
    graph.initializer.extend(inits)
    onnx.save(model, str(dst))


def check(fp32: Path, small: Path, heads: dict, norms: np.ndarray) -> None:
    """Stop the build if the small model disagrees with the original."""
    import onnxruntime as ort
    from PIL import Image

    from unmask.media import crops_for_scene

    crops = [
        c
        for f in sorted((ROOT / "app/frontend/assets/samples").glob("*.jpg"))
        for c in crops_for_scene(np.asarray(Image.open(f).convert("RGB")), 224)
    ]
    x = np.stack(crops).transpose(0, 3, 1, 2).astype(np.float32) / 255
    w = np.array(heads["scene"]["weight"], np.float32)
    (a, cam_a), (b, cam_b) = (
        ort.InferenceSession(str(p)).run(None, {"image": x, "head": w, "norms": norms}) for p in (fp32, small)
    )
    gap = float(np.abs((a - b) @ w).max() / heads["scene"]["temperature"])
    print(f"largest logit gap {gap:.3f}, mean heatmap gap {np.abs(cam_a - cam_b).mean():.4f}")
    if gap > 0.35:
        raise SystemExit("The 8-bit file does not reproduce the original scores.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--out", type=Path, default=ROOT / "app/frontend/model")
    ap.add_argument("--fp32", type=Path, help="also keep the unquantised model here")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dets = {k: CLIPDetector.load(str(args.models / f"{k}.pt")) for k in ("face", "scene")}
    a, b = (d.vision.state_dict() for d in dets.values())
    tuned = {k.removeprefix("vision.") for k in dets["face"].tuned_keys()}
    if any(not torch.equal(a[k], b[k]) for k in a if k not in tuned):
        raise SystemExit("The detectors no longer share a backbone, so each needs its own encoder.")
    heads = {
        k: {
            "weight": [round(x, 7) for x in d.head[1].weight[0].tolist()],
            "bias": d.head[1].bias.item(),
            "temperature": d.spec.temperature,
        }
        for k, d in dets.items()
    }
    norms = {k: norm_weights(d).numpy().astype("<f4") for k, d in dets.items()}
    (args.out / "norms.bin").write_bytes(norms["face"].tobytes() + norms["scene"].tobytes())
    (args.out / "heads.json").write_text(json.dumps({"size": 224, **heads}))

    with tempfile.TemporaryDirectory() as tmp:
        fp32, prepared = Path(tmp) / "fp32.onnx", Path(tmp) / "prepared.onnx"
        torch.onnx.export(
            WebEncoder(dets["face"]).eval(),
            (torch.rand(2, 3, 224, 224), torch.rand(768), torch.from_numpy(norms["face"])),
            str(fp32),
            input_names=["image", "head", "norms"],
            output_names=["features", "cam"],
            dynamic_axes={"image": {0: "n"}, "features": {0: "n"}, "cam": {0: "n"}},
            opset_version=17,
            dynamo=False,
        )
        quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
        store_8bit(prepared, args.out / "encoder.onnx")
        check(fp32, args.out / "encoder.onnx", heads, norms["scene"])
        if args.fp32:
            shutil.copy(fp32, args.fp32)
    shutil.copy(hf_hub_download(YUNET_REPO, YUNET_FILE), args.out / "faces.onnx")
    for k in ("face", "scene"):
        shutil.copy(args.models / f"{k}_results.json", args.out)
    print({f.name: f"{f.stat().st_size / 1e6:.1f} MB" for f in sorted(args.out.iterdir())})


if __name__ == "__main__":
    main()
