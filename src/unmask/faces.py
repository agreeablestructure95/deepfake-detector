"""Face finding and cropping.

Uses OpenCV's YuNet detector (a small ONNX model, accurate and fast on CPU),
fetched once from the Hugging Face Hub. If it cannot be loaded, falls back to
OpenCV's bundled Haar cascade, which is weaker but needs no download.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np

YUNET_REPO = "opencv/face_detection_yunet"
YUNET_FILE = "face_detection_yunet_2023mar.onnx"


@dataclass
class Face:
    box: tuple[int, int, int, int]  # x, y, w, h in the original image
    score: float
    crop: np.ndarray  # RGB uint8, square, includes a margin around the face


def _square(box, shape, margin: float):
    x, y, w, h = box
    cx, cy = x + w / 2, y + h / 2
    H, W = shape[:2]
    side = min(max(w, h) * margin, W, H)
    x0 = round(min(max(cx - side / 2, 0), W - side))
    y0 = round(min(max(cy - side / 2, 0), H - side))
    s = round(side)
    return x0, y0, s, s


def _yunet_path() -> str | None:
    path = os.environ.get("UNMASK_YUNET")
    if path and os.path.exists(path):
        return path
    try:
        from huggingface_hub import hf_hub_download

        return hf_hub_download(YUNET_REPO, YUNET_FILE)
    except Exception:
        return None


class FaceFinder:
    def __init__(self, min_size: int = 40, margin: float = 1.3, max_faces: int = 4, threshold: float = 0.7):
        self.min_size = min_size
        self.margin = margin
        self.max_faces = max_faces
        self._yunet = None
        path = _yunet_path()
        if path:
            try:
                self._yunet = cv2.FaceDetectorYN.create(path, "", (320, 320), threshold, 0.3, 5000)
            except Exception:
                self._yunet = None
        if self._yunet is None:
            self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    @property
    def backend(self) -> str:
        return "yunet" if self._yunet is not None else "opencv-haar"

    def _detect(self, rgb: np.ndarray) -> list[tuple[tuple[int, int, int, int], float]]:
        H, W = rgb.shape[:2]
        if self._yunet is not None:
            self._yunet.setInputSize((W, H))
            _, found = self._yunet.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if found is None:
                return []
            return [((int(f[0]), int(f[1]), int(f[2]), int(f[3])), float(f[-1])) for f in found]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        found = self._haar.detectMultiScale(gray, 1.1, 6, minSize=(self.min_size, self.min_size))
        return [((int(x), int(y), int(w), int(h)), 1.0) for x, y, w, h in found]

    def find(self, rgb: np.ndarray) -> list[Face]:
        dets = [d for d in self._detect(rgb) if min(d[0][2], d[0][3]) >= self.min_size]
        dets.sort(key=lambda d: d[0][2] * d[0][3], reverse=True)
        faces = []
        for box, score in dets[: self.max_faces]:
            x, y, w, h = _square(box, rgb.shape, self.margin)
            if w <= 0:
                continue
            faces.append(Face(box=(x, y, w, h), score=score, crop=rgb[y : y + h, x : x + w].copy()))
        return faces
