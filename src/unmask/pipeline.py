"""End-to-end analysis of an image or a video.

Two detectors look for two different things:

* the **face** model scores face crops for manipulation (face swaps,
  reenactment, face editing), and
* the **scene** model scores the whole image for signs of being produced by
  a generator (diffusion models, GANs).

The overall verdict uses whichever signal is more suspicious, and the result
keeps every signal so the interface can show why.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .calibration import probability, verdict
from .faces import FaceFinder
from .media import crops_for_scene, sample_frames, to_tensor_batch
from .model import CLIPDetector


def _jpeg_b64(rgb: np.ndarray, max_side: int = 640) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        s = max_side / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


@dataclass
class Analyzer:
    face_model: CLIPDetector | None = None
    scene_model: CLIPDetector | None = None
    finder: FaceFinder | None = None
    video_frames: int = 24

    def __post_init__(self):
        if self.face_model is None and self.scene_model is None:
            raise ValueError("At least one detector is required.")
        self.finder = self.finder or FaceFinder()
        torch.set_grad_enabled(False)

    # ----- building blocks ----------------------------------------------
    def _score_faces(self, crops: list[np.ndarray], heatmaps: bool) -> list[dict]:
        m = self.face_model
        x = to_tensor_batch(crops, m.spec.image_size)
        if heatmaps:
            logits, cams = m.saliency(x)
            cams = cams.numpy()
        else:
            logits, cams = m(x), None
        out = []
        for i, logit in enumerate(logits.tolist()):
            p = probability(logit, m.spec.temperature)
            item = {"logit": logit, "p_fake": p, "verdict": verdict(p)}
            if cams is not None:
                item["heatmap"] = np.round(cams[i], 3).tolist()
            out.append(item)
        return out

    def _score_scene(self, rgb: np.ndarray) -> dict:
        m = self.scene_model
        crops = crops_for_scene(rgb, m.spec.image_size)
        logits = m(to_tensor_batch(crops, m.spec.image_size))
        logit = float(logits.mean())
        p = probability(logit, m.spec.temperature)
        return {"logit": logit, "p_fake": p, "verdict": verdict(p), "crops": len(crops)}

    # ----- public API ---------------------------------------------------
    def analyze_image(self, rgb: np.ndarray) -> dict:
        t0 = time.perf_counter()
        faces_out = []
        if self.face_model is not None:
            faces = self.finder.find(rgb)
            if faces:
                scores = self._score_faces([f.crop for f in faces], heatmaps=True)
                for f, s in zip(faces, scores, strict=True):
                    faces_out.append({"box": list(f.box), "detector_score": round(f.score, 3), **s})
        scene = self._score_scene(rgb) if self.scene_model is not None else None

        signals = [s["p_fake"] for s in faces_out] + ([scene["p_fake"]] if scene else [])
        if not signals:
            return {
                "kind": "image",
                "status": "no_signal",
                "message": "No face was found and the AI-image model is not loaded.",
                "faces": [],
                "scene": None,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000),
            }
        p = max(signals)
        return {
            "kind": "image",
            "status": "ok",
            "p_fake": p,
            "verdict": verdict(p),
            "deciding_signal": "scene" if scene and p == scene["p_fake"] else "face",
            "faces": faces_out,
            "scene": scene,
            "size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000),
        }

    def analyze_video(self, path: str) -> dict:
        t0 = time.perf_counter()
        frames, stamps, duration = sample_frames(path, self.video_frames)
        timeline = []
        face_logits = []
        worst = None  # (p, frame_index, face_index)
        crops, owners = [], []
        if self.face_model is not None:
            for fi, fr in enumerate(frames):
                for k, face in enumerate(self.finder.find(fr)[:2]):
                    crops.append(face.crop)
                    owners.append((fi, k, face.box))
        per_frame: dict[int, list[dict]] = {}
        if crops:
            scores = self._score_faces(crops, heatmaps=False)
            for (fi, _k, box), s in zip(owners, scores, strict=True):
                per_frame.setdefault(fi, []).append({"box": list(box), **s})
                face_logits.append(s["logit"])
                if worst is None or s["p_fake"] > worst[0]:
                    worst = (s["p_fake"], fi, len(per_frame[fi]) - 1)

        for fi, t in enumerate(stamps):
            fs = per_frame.get(fi, [])
            timeline.append(
                {"t": round(t, 2), "faces": len(fs), "p_fake": max((f["p_fake"] for f in fs), default=None)}
            )

        result = {
            "kind": "video",
            "duration_s": round(duration, 2),
            "frames_analyzed": len(frames),
            "frames_with_faces": len(per_frame),
            "timeline": timeline,
        }

        if face_logits:
            m = self.face_model
            # Mean logit over all face crops: one confident frame cannot flip
            # the verdict on its own, which keeps false alarms down.
            logit = float(np.mean(face_logits))
            p = probability(logit, m.spec.temperature)
            _, fi, k = worst
            face = per_frame[fi][k]
            x, y, w, h = face["box"]
            crop = frames[fi][y : y + h, x : x + w]
            _, cam = m.saliency(to_tensor_batch([crop], m.spec.image_size))
            result.update(
                status="ok",
                p_fake=p,
                verdict=verdict(p),
                deciding_signal="face",
                keyframe={
                    "t": round(stamps[fi], 2),
                    "image": _jpeg_b64(frames[fi]),
                    "size": [int(frames[fi].shape[1]), int(frames[fi].shape[0])],
                    "box": face["box"],
                    "p_fake": face["p_fake"],
                    "heatmap": np.round(cam[0].numpy(), 3).tolist(),
                },
            )
        elif self.scene_model is not None:
            scenes = [self._score_scene(fr) for fr in frames[:: max(1, len(frames) // 8)]]
            logit = float(np.mean([s["logit"] for s in scenes]))
            p = probability(logit, self.scene_model.spec.temperature)
            result.update(status="ok", p_fake=p, verdict=verdict(p), deciding_signal="scene")
        else:
            result.update(status="no_signal", message="No faces were found in the sampled frames.")
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000)
        return result
