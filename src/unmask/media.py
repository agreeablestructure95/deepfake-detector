"""Reading images and sampling video frames."""

from __future__ import annotations

import io

import cv2
import numpy as np
from PIL import Image, ImageOps

MAX_SIDE = 2400  # larger uploads are downscaled before analysis (phone photos are ~4000 px)


def load_image(data: bytes) -> np.ndarray:
    """Decode bytes to an RGB uint8 array, applying EXIF rotation."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS)
    return np.asarray(img)


def sample_frames(path: str, n: int = 24) -> tuple[list[np.ndarray], list[float], float]:
    """Evenly sample up to n RGB frames. Returns (frames, timestamps_s, duration_s)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if total <= 0:
        raise ValueError("The video has no readable frames.")
    idx = np.unique(np.linspace(0, total - 1, num=min(n, total)).round().astype(int))
    frames, stamps = [], []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, bgr = cap.read()
        if not ok:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(h, w) > MAX_SIDE:
            s = MAX_SIDE / max(h, w)
            rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        frames.append(rgb)
        stamps.append(float(i) / fps)
    cap.release()
    if not frames:
        raise ValueError("The video has no readable frames.")
    return frames, stamps, total / fps


def to_tensor_batch(images: list[np.ndarray], size: int):
    """Resize RGB uint8 arrays to size x size and stack as float tensor in [0, 1]."""
    import torch

    arr = [cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images]
    x = torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).float() / 255.0
    return x


def crops_for_scene(rgb: np.ndarray, size: int) -> list[np.ndarray]:
    """Five crops (centre and corners) at native resolution.

    Resizing erases the high-frequency traces that generators leave, and it
    also smuggles in a shortcut: if one class is resized more often than the
    other during training, the detector learns "smooth means fake". So the
    scene model only ever sees unresized pixels; small images are the
    exception and are upscaled to the crop size.
    """
    h, w = rgb.shape[:2]
    if min(h, w) < size:
        s = size / min(h, w)
        rgb = cv2.resize(
            rgb, (max(size, round(w * s)), max(size, round(h * s))), interpolation=cv2.INTER_CUBIC
        )
        h, w = rgb.shape[:2]
    ys = [(h - size) // 2, 0, 0, h - size, h - size]
    xs = [(w - size) // 2, 0, w - size, 0, w - size]
    # copies, so the full-size image can be freed once its crops are taken
    return [rgb[y : y + size, x : x + size].copy() for y, x in zip(ys, xs, strict=True)]
