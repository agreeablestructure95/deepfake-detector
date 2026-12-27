"""Collect the training crops for the AI-generated image detector.

    python scripts/scene_data.py --shard 0 --shards 8 --out crops

Real photos come from six collections and generated ones from several thousand
models, because a detector trained on one source of photos learns that source
instead of what makes a photo real. Images are read straight from the public
parquet files on the Hugging Face Hub; only 224 px crops are kept.
"""

import argparse
import io
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

SIZE = 224
OPENFAKE = "datasets/ComplexDataLab/OpenFake/core"
FORENSICS = "datasets/OwensLab/CommunityForensics-Small/data"
TINY = "datasets/TheKernel01/Tiny-GenImage/data"
# generators in OpenFake's test split: the detector must never have met them
HIDDEN = {
    "z-image-turbo", "flux.2-klein-9b", "illustrious", "gpt-image-1.5", "gpt-image-2", "midjourney-7",
    "veo-3", "recraft-v3", "recraft-v2", "wan-video-2.5", "lumina-17-2-25", "sora-2", "ernie-image-turbo",
    "ernie-image", "seedream-v5.0", "ideogram-2.0", "nano-banana-pro", "halfmoon-4-4-25", "aurora-20-1-25",
    "frames-23-1-25",
}  # fmt: skip
FILTERS = [Image.Resampling.BICUBIC, Image.Resampling.BILINEAR, Image.Resampling.LANCZOS]


def recompress(img: Image.Image, rng: random.Random) -> Image.Image:
    buf = io.BytesIO()
    kind = "WEBP" if rng.random() < 0.15 else "JPEG"
    img.save(buf, kind, quality=rng.randint(45, 98))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def view(img: Image.Image, rng: random.Random) -> np.ndarray:
    """One crop, after what usually happens to a picture before anyone checks it.

    It is shrunk (or not), saved again, sometimes shrunk and saved a second
    time, and then cut at its native resolution. Real and generated images get
    exactly the same treatment, so size and file format say nothing.
    """
    for again in range(2):
        if again and rng.random() < 0.6:
            break
        short = min(img.size)
        low = max(0.3, SIZE / short) if short > SIZE else 1.0
        s = rng.uniform(low, 1.0) if rng.random() < 0.75 else 1.0
        if s < 1:
            img = img.resize(
                (max(SIZE, round(img.width * s)), max(SIZE, round(img.height * s))), rng.choice(FILTERS)
            )
        img = recompress(img, rng)
    if min(img.size) < SIZE:
        k = SIZE / min(img.size)
        img = img.resize((max(SIZE, round(img.width * k)), max(SIZE, round(img.height * k))), FILTERS[0])
    x, y = rng.randint(0, img.width - SIZE), rng.randint(0, img.height - SIZE)
    return np.asarray(img.crop((x, y, x + SIZE, y + SIZE)))


def openfake(fs, files, rng):
    for path in files:
        f = pq.ParquetFile(fs.open(path, block_size=2**23, cache_type="readahead"), pre_buffer=False)
        group = rng.randrange(max(1, f.num_row_groups - 1))  # the last group is often a stub
        for batch in f.iter_batches(8, row_groups=[group], columns=["image", "label", "model"]):
            for row in batch.to_pylist():
                if row["model"] not in HIDDEN:
                    yield row["image"]["bytes"], int(row["label"] == "fake"), row["model"], "modern"


def forensics(name, rng, per_model, reals, tmp):
    url = f"https://huggingface.co/{FORENSICS[:-5]}/resolve/main/data/{name}"
    subprocess.run(["curl", "-sfL", "--retry", "4", "-o", str(tmp), url], check=True)
    f = pq.ParquetFile(tmp, pre_buffer=False)
    meta = f.read(columns=["model_name", "label", "nsfw_flag"]).to_pylist()
    keep, seen, order = set(), {}, list(range(len(meta)))
    rng.shuffle(order)
    per_model = max(per_model, 500 // max(1, len({m["model_name"] for m in meta if int(m["label"])})))
    for i in order:
        m = meta[i]
        limit = per_model if int(m["label"]) else reals
        if not m["nsfw_flag"] and seen.get(m["model_name"], 0) < limit:
            seen[m["model_name"]] = seen.get(m["model_name"], 0) + 1
            keep.add(i)
    i = 0
    for batch in f.iter_batches(8, columns=["image_data"]):
        for v in batch.column(0):
            if i in keep:
                yield v.as_py(), int(meta[i]["label"]), meta[i]["model_name"], "older"
            i += 1
    tmp.unlink()


def tiny(fs, path, rng):
    f = pq.ParquetFile(fs.open(path, block_size=2**23, cache_type="readahead"), pre_buffer=False)
    for batch in f.iter_batches(8, columns=["image", "label", "generator"]):
        for row in batch.to_pylist():
            if rng.random() < 0.6:
                y = row["label"]
                yield (
                    row["image"]["bytes"],
                    int(y == "fake" if isinstance(y, str) else y),
                    f"genimage-{row['generator']}",
                    "older",
                )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--openfake", type=int, default=13, help="row groups per shard, about 70 images each")
    ap.add_argument("--views", type=int, default=2, help="crops per image")
    ap.add_argument("--out", type=Path, default=Path("crops"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng, fs = random.Random(args.shard), HfFileSystem()
    Image.MAX_IMAGE_PIXELS = None

    pick = random.Random(0)  # every shard draws the same order, then takes its own slice
    files = sorted(f for f in fs.glob(f"{OPENFAKE}/*.parquet") if "/train" in f)
    pick.shuffle(files)
    streams = [openfake(fs, files[args.shard :: args.shards][: args.openfake], rng)]
    cf = json.loads((Path(__file__).parent / "scene_files.json").read_text())
    for name in (cf["generated"] + cf["real"])[args.shard :: args.shards]:
        streams.append(forensics(name, rng, 8, 1100, args.out / "download.parquet"))
    tinies = [f"{TINY}/train-{i:05d}-of-00014.parquet" for i in (1, 6, 9, 12)]
    streams += [tiny(fs, p, rng) for p in tinies[args.shard :: args.shards]]

    crops, rows = [], []
    for stream in streams:
        n = len(rows)
        try:
            for data, y, source, era in stream:
                try:
                    img = Image.open(io.BytesIO(data)).convert("RGB")
                    for _ in range(args.views):
                        crops.append(view(img, rng))
                        rows.append([y, source, era])
                except OSError:
                    continue  # a damaged image
        except Exception as e:  # a lost connection costs one file, not the shard
            print("stopped early:", repr(e)[:200], flush=True)
        print(len(rows) - n, "crops", rows[-1] if rows else "", flush=True)
    np.save(args.out / f"{args.shard}.npy", np.stack(crops))
    (args.out / f"{args.shard}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
