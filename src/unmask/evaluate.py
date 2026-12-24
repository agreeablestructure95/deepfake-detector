"""Evaluate a checkpoint on one or more test sets.

    python -m unmask.evaluate runs/face/best.pt \
        --set "FF++ (in-domain)=data/ffpp/test" \
        --set "Celeb-DF v2 (unseen)=data/celebdf/test" \
        --out docs/results_face.json

Reporting an unseen dataset matters: in-domain scores are easy to inflate,
while cross-dataset AUC is what shows whether a detector generalises.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .calibration import probability
from .data import ImageFolderDataset, list_split
from .metrics import summarize
from .model import CLIPDetector
from .train import predict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--set", action="append", required=True, help='"Name=path/to/split"')
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPDetector.load(args.checkpoint).to(device)
    t = model.spec.temperature
    results = {"checkpoint": Path(args.checkpoint).name, "temperature": t, "sets": {}}
    for entry in args.set:
        name, path = entry.split("=", 1)
        ds = ImageFolderDataset(list_split(path), model.spec.image_size, train=False, mode=model.spec.kind)
        logits, labels = predict(model, DataLoader(ds, args.batch_size, num_workers=4), device)
        probs = np.array([probability(float(z), t) for z in logits])
        results["sets"][name] = summarize(labels, probs)
        print(name, json.dumps(results["sets"][name]))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
