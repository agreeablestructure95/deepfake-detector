"""Training data: a folder of real and fake images, plus robustness augmentations.

Expected layout (one root per dataset, any depth below real/ and fake/):

    data/ffpp/train/real/*.jpg
    data/ffpp/train/fake/*.jpg
    data/ffpp/val/real/...
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, WeightedRandomSampler

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def list_split(root: str | Path) -> list[tuple[Path, int]]:
    root = Path(root)
    items = []
    for label, name in ((0, "real"), (1, "fake")):
        d = root / name
        if d.exists():
            items += [(p, label) for p in sorted(d.rglob("*")) if p.suffix.lower() in EXTS]
    if not items:
        raise FileNotFoundError(f"No images under {root}/real or {root}/fake")
    return items


class Degrade:
    """Random social-media style damage: resizing, blur and JPEG recompression.

    Detectors trained on pristine files learn to spot compression differences
    instead of manipulation, and then fail on anything shared online. Training
    on degraded copies forces them to rely on sturdier evidence.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p * 0.5:
            s = random.uniform(0.5, 1.0)
            w, h = img.size
            img = img.resize((max(8, int(w * s)), max(8, int(h * s))), Image.Resampling.BILINEAR)
        if random.random() < self.p * 0.3:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 1.5)))
        if random.random() < self.p:
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=random.randint(40, 95))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        return img


class ImageFolderDataset(Dataset):
    def __init__(self, items, size: int = 224, train: bool = False, mode: str = "face"):
        self.items = items
        self.size = size
        self.train = train
        self.mode = mode
        self.degrade = Degrade()

    def __len__(self):
        return len(self.items)

    def _fit(self, img: Image.Image) -> Image.Image:
        s = self.size
        if self.mode == "face":  # face crops are already tight: resize
            return img.resize((s, s), Image.Resampling.BICUBIC)
        # scene: crop instead of resize to keep generator traces intact
        w, h = img.size
        if min(w, h) < s:
            scale = s / min(w, h)
            img = img.resize((int(w * scale) + 1, int(h * scale) + 1), Image.Resampling.BICUBIC)
            w, h = img.size
        if self.train:
            x, y = random.randint(0, w - s), random.randint(0, h - s)
        else:
            x, y = (w - s) // 2, (h - s) // 2
        return img.crop((x, y, x + s, y + s))

    def __getitem__(self, i):
        path, label = self.items[i]
        img = Image.open(path).convert("RGB")
        if self.train:
            img = self.degrade(img)
            if random.random() < 0.5:
                img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        img = self._fit(img)
        x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).float() / 255.0
        return x, torch.tensor(float(label))


def balanced_sampler(items) -> WeightedRandomSampler:
    """Deepfake datasets usually hold several fakes per real video: rebalance."""
    labels = np.array([lab for _, lab in items])
    counts = np.bincount(labels, minlength=2).astype(float)
    weights = 1.0 / counts[labels]
    return WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(items), replacement=True)
