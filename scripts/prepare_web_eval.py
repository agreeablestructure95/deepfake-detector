"""Rebuild the held-out test images used by scripts/build_baseline.py.

    python scripts/prepare_web_eval.py --out data/web_eval

Same files, same split, same frames, so the browser version can be scored on
exactly the images behind the published numbers. Writes PNG face crops,
JPEG scene images, and index.json.
"""

import argparse
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from build_baseline import GENERATORS

from unmask.faces import FaceFinder
from unmask.media import sample_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/web_eval"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = []

    root = Path(snapshot_download("dfb-data/deep-fake-detection-cropped", repo_type="dataset"))
    vids = sorted((root / "1/DFDC_Dataset").rglob("*.mp4"))
    random.Random(0).shuffle(vids)
    ids = np.arange(len(vids))
    np.random.default_rng(0).shuffle(ids)
    finder = FaceFinder(max_faces=1)
    for g in sorted(ids[: len(ids) // 5]):
        frames, _, _ = sample_frames(str(vids[g]), 3)
        for i, fr in enumerate(frames):
            found = finder.find(fr)
            name = f"face_{g}_{i}.png"
            Image.fromarray(found[0].crop if found else fr).save(args.out / name, compress_level=1)
            index.append(
                {
                    "file": name,
                    "kind": "face",
                    "label": int(vids[g].parent.name.lower() == "fake"),
                    "video": int(g),
                }
            )

    repo = "TheKernel01/Tiny-GenImage"
    files = sorted(
        f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith("data/validation-")
    )
    random.Random(0).shuffle(files)
    import pyarrow.parquet as pq

    for n, row in enumerate(pq.read_table(hf_hub_download(repo, files[0], repo_type="dataset")).to_pylist()):
        name = f"scene_{n}.jpg"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(args.out / name, "JPEG", quality=90)
        index.append(
            {
                "file": name,
                "kind": "scene",
                "label": int(row["label"]),
                "generator": GENERATORS[int(row["generator"])],
            }
        )
    (args.out / "index.json").write_text(json.dumps(index))
    print(len(index), "images,", sum(r["kind"] == "face" for r in index), "face crops")


if __name__ == "__main__":
    main()
