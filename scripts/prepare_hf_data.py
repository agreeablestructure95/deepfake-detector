"""Download the public training data and lay it out as real/ and fake/ folders.

    python scripts/prepare_hf_data.py --out data

Creates
  data/dfdc/{train,val,test}/{real,fake}/        face crops, split by video
  data/genimage/{train,val}/{real,fake}/         all generators
  data/genimage/test_heldout/{real,fake}/        BigGAN and Midjourney only
and leaves the held-out generators out of genimage/train entirely, so the
test_heldout score measures generalisation to unseen generators.
"""

from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import cv2
from PIL import Image

from unmask.faces import FaceFinder
from unmask.media import sample_frames

GENERATORS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
HELD_OUT = {"BigGAN", "Midjourney"}


def dfdc(out: Path, frames: int):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("dfb-data/deep-fake-detection-cropped", repo_type="dataset"))
    vids = sorted((root / "1/DFDC_Dataset").rglob("*.mp4"))
    random.Random(0).shuffle(vids)
    n = len(vids)
    n_test, n_val = n // 5, n // 10

    def which(i):
        return "test" if i < n_test else "val" if i < n_test + n_val else "train"

    split = {v: which(i) for i, v in enumerate(vids)}
    finder = FaceFinder(max_faces=1)
    for i, v in enumerate(vids):
        label = "fake" if v.parent.name.lower() == "fake" else "real"
        dest = out / "dfdc" / split[v] / label
        dest.mkdir(parents=True, exist_ok=True)
        try:
            frs, _, _ = sample_frames(str(v), frames)
        except ValueError:
            continue
        for k, fr in enumerate(frs):
            faces = finder.find(fr)
            crop = faces[0].crop if faces else fr
            crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
            cv2.imwrite(
                str(dest / f"{v.stem}_{k:02d}.jpg"),
                cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
        if i % 250 == 0:
            print(f"dfdc {i}/{n}", flush=True)


def genimage(out: Path, train_shards: int | None, val_shards: int | None):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo = "TheKernel01/Tiny-GenImage"
    files = HfApi().list_repo_files(repo, repo_type="dataset")
    for split, prefix, limit in (("train", "train", train_shards), ("val", "validation", val_shards)):
        shards = sorted(f for f in files if f.startswith(f"data/{prefix}-"))[: limit or None]
        for f in shards:
            for row in pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist():
                gen = GENERATORS[int(row["generator"])]
                label = "fake" if int(row["label"]) else "real"
                if split == "train" and gen in HELD_OUT:
                    continue  # never train on held-out generators
                if split == "val" and gen in HELD_OUT:
                    target = "test_heldout"
                else:
                    target = split
                dest = out / "genimage" / target / label / gen
                dest.mkdir(parents=True, exist_ok=True)
                img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                img.save(dest / f"{len(list(dest.iterdir())):06d}.png")
            print(f"genimage {f} done", flush=True)
    # real photos for the held-out test: copy a share of the validation reals
    reals = sorted((out / "genimage/val/real").rglob("*.png"))
    dest = out / "genimage/test_heldout/real/Real"
    dest.mkdir(parents=True, exist_ok=True)
    for p in reals[::3]:
        p.rename(dest / p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--train-shards", type=int, default=None, help="limit GenImage shards (default all)")
    ap.add_argument("--val-shards", type=int, default=None)
    ap.add_argument("--only", choices=["dfdc", "genimage"], default=None)
    args = ap.parse_args()
    out = Path(args.out)
    if args.only in (None, "dfdc"):
        dfdc(out, args.frames)
    if args.only in (None, "genimage"):
        genimage(out, args.train_shards, args.val_shards)


if __name__ == "__main__":
    main()
