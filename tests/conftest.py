import numpy as np
import pytest
import torch
from transformers import CLIPVisionConfig

from unmask.faces import Face
from unmask.model import CLIPDetector, DetectorSpec


def tiny_detector(kind="face", temperature=1.0) -> CLIPDetector:
    """A randomly initialised, very small CLIP so tests run in seconds offline."""
    torch.manual_seed(0)
    cfg = CLIPVisionConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=64,
        patch_size=16,
    )
    m = CLIPDetector.from_config(cfg, DetectorSpec(image_size=64, kind=kind, temperature=temperature))
    return m.eval()


class FixedFinder:
    """Pretends there is one face in the middle of every image."""

    backend = "fixed"

    def find(self, rgb):
        h, w = rgb.shape[:2]
        s = min(h, w) // 2
        x, y = (w - s) // 2, (h - s) // 2
        return [Face(box=(x, y, s, s), score=0.99, crop=rgb[y : y + s, x : x + s].copy())]


class NoFaces:
    backend = "none"

    def find(self, rgb):
        return []


@pytest.fixture
def image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)


@pytest.fixture
def video(tmp_path):
    import cv2

    path = str(tmp_path / "clip.mp4")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    rng = np.random.default_rng(1)
    for _ in range(30):
        out.write(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8))
    out.release()
    return path
