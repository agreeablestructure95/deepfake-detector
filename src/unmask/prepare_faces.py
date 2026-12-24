"""Extract face crops from video datasets into the real/ fake/ folder layout.

    python -m unmask.prepare_faces --videos path/to/real_videos --label real \
        --out data/ffpp/train --frames 16

Run it once per (folder, label). Crops from the same video share a name
prefix so splits can be made per video, never per frame: frames of one
video in both train and test would leak and inflate the scores.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .faces import FaceFinder
from .media import sample_frames

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--label", choices=["real", "fake"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args(argv)

    finder = FaceFinder(max_faces=1)
    dest = Path(args.out) / args.label
    dest.mkdir(parents=True, exist_ok=True)
    videos = [p for p in sorted(Path(args.videos).rglob("*")) if p.suffix.lower() in VIDEO_EXTS]
    print(f"{len(videos)} videos, face backend: {finder.backend}")
    kept = 0
    for n, vid in enumerate(videos):
        try:
            frames, _, _ = sample_frames(str(vid), args.frames)
        except ValueError:
            continue
        for i, fr in enumerate(frames):
            faces = finder.find(fr)
            if not faces:
                continue
            crop = cv2.resize(faces[0].crop, (args.size, args.size), interpolation=cv2.INTER_AREA)
            name = f"{vid.parent.name}_{vid.stem}_{i:02d}.jpg"
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(dest / name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
        if n % 50 == 0:
            print(f"{n}/{len(videos)} videos, {kept} crops")
    print(f"done: {kept} crops in {dest}")


if __name__ == "__main__":
    main()
