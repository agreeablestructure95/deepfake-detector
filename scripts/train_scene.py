"""Tune CLIP's norm layers to spot AI-generated images.

    python scripts/train_scene.py --crops crops --out scene.pt --hours 5

Runs on an ordinary CPU: only 0.1% of the weights are trained. Several runs
with different seeds are averaged afterwards with --average.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from unmask.model import CLIPDetector, DetectorSpec


class Crops:
    """Balanced draws: as many real as generated, old and new, and every photo collection equally often."""

    def __init__(self, folder: Path, modern: float, seed: int):
        self.rng, self.modern, self.arrays, pools = np.random.default_rng(seed), modern, [], {}
        for f in sorted(folder.glob("*.npy"), key=lambda p: p.stem):
            self.arrays.append(np.load(f, mmap_mode="r"))
            for i, (y, source, era) in enumerate(json.loads(f.with_suffix(".json").read_text())):
                name = "imagenet" if source.startswith("genimage") else source
                pools.setdefault((era, y), {}).setdefault(name if not y else "", []).append(
                    (len(self.arrays) - 1, i)
                )
        self.pools = {k: list(v.values()) for k, v in pools.items()}
        print(
            {f"{e} {'generated' if y else 'real'}": {len(g) for g in v} for (e, y), v in self.pools.items()}
        )

    def batch(self, n: int):
        rng, xs, ys = self.rng, [], []
        for _ in range(n):
            y = int(rng.random() < 0.5)
            groups = self.pools["modern" if rng.random() < self.modern else "older", y]
            group = groups[rng.integers(len(groups))]
            a, i = group[rng.integers(len(group))]
            x = np.array(self.arrays[a][i])
            if rng.random() < 0.5:
                x = x[:, ::-1]
            if rng.random() < 0.2:
                _, code = cv2.imencode(
                    ".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 96))]
                )
                x = cv2.imdecode(code, cv2.IMREAD_COLOR)[..., ::-1]
            xs.append(np.ascontiguousarray(x))
            ys.append(y)
        return torch.from_numpy(np.stack(xs)).permute(0, 3, 1, 2).float() / 255, torch.tensor(ys).float()


def train(args):
    torch.manual_seed(args.seed)
    cpu = Path("/proc/cpuinfo").read_text()
    half = "bf16" in cpu  # half precision only helps where the processor supports it
    data = Crops(args.crops, args.modern, args.seed)
    model = CLIPDetector.from_backbone(
        DetectorSpec(backbone="openai/clip-vit-base-patch16", image_size=224, kind="scene")
    )
    groups = model.ln_tuning()
    peak = {"layernorm": args.lr, "head": args.lr * 10}
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    start, limit, seen, losses, last = time.time(), args.hours * 3600, 0, [], 0.0
    model.train()
    while (done := (time.time() - start) / limit) < 1:
        for g in opt.param_groups:  # short warm-up, then a cosine down to zero at the time limit
            g["lr"] = peak[g["name"]] * min(1, done / 0.03 + 0.02) * (1 + math.cos(math.pi * done)) / 2
        opt.zero_grad()
        for _ in range(4):
            x, y = data.batch(8)
            with torch.autocast("cpu", torch.bfloat16, enabled=half):
                z = model(x)
            loss = loss_fn(z.float(), y) / 4
            loss.backward()
            losses.append(loss.item() * 4)
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        seen += 32
        if time.time() - last > 600 or seen == 320:
            last = time.time()
            print(
                f"{seen} crops, {seen / (last - start):.1f} a second, loss {np.mean(losses[-400:]):.3f}, half {half}",
                flush=True,
            )
            model.save(str(args.out))
    model.save(str(args.out))
    print("trained on", seen, "crops")


def average(paths: list[Path], out: Path):
    """The mean of several runs. They start alike and move little, so the mean is a detector too."""
    runs = [torch.load(p, map_location="cpu", weights_only=False) for p in paths]
    state = {
        k: torch.stack([r["state_dict"][k].float() for r in runs]).mean(0) for k in runs[0]["state_dict"]
    }
    torch.save({**runs[0], "state_dict": state}, out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, default=Path("crops"))
    ap.add_argument("--out", type=Path, default=Path("scene.pt"))
    ap.add_argument("--hours", type=float, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--modern", type=float, default=0.5, help="share of crops from 2023-2026 generators")
    ap.add_argument("--average", type=Path, nargs="+")
    args = ap.parse_args()
    average(args.average, args.out) if args.average else train(args)
