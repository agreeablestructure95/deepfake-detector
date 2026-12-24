"""Build the CPU baseline detectors: frozen CLIP features + logistic regression.

This is the UnivFD recipe (Ojha et al., CVPR 2023): CLIP's image features
already separate real from generated images surprisingly well, so a linear
classifier on top of frozen features is a strong, cheap baseline that needs
no GPU. The learned weights drop straight into CLIPDetector's linear head,
so the app runs it exactly like a fine-tuned model. LN-tuning on a GPU
(unmask.train) is the next step up.

    python scripts/build_baseline.py scene --shards 2 --val-shards 1
    python scripts/build_baseline.py face --frames 3

Data (downloaded from the Hugging Face Hub):
  scene: TheKernel01/Tiny-GenImage  (GenImage subset, CC BY-NC-SA 4.0)
  face:  dfb-data/deep-fake-detection-cropped  (face crops from DFDC videos)
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression

from unmask.calibration import fit_temperature
from unmask.faces import FaceFinder
from unmask.media import crops_for_scene, sample_frames, to_tensor_batch
from unmask.metrics import summarize
from unmask.model import CLIPDetector, DetectorSpec

GENERATORS = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
HELD_OUT = {"BigGAN", "Midjourney"}  # never seen in the generalisation experiment
OUT = Path("runs/baseline")


@torch.no_grad()
def features(model: CLIPDetector, images: list[np.ndarray], bs: int = 32) -> np.ndarray:
    out = []
    for i in range(0, len(images), bs):
        x = to_tensor_batch(images[i : i + bs], model.spec.image_size)
        out.append(model.vision(pixel_values=model.normalize(x)).pooler_output.numpy())
        if (i // bs) % 10 == 0:
            print(f"  features {i + len(images[i : i + bs])}/{len(images)}", flush=True)
    return np.concatenate(out)


def fit(train_x, train_y, val_x, val_y) -> tuple[LogisticRegression, float]:
    best, best_auc = None, -1
    for c in (0.01, 0.03, 0.1, 0.3, 1.0):
        clf = LogisticRegression(C=c, max_iter=3000, class_weight="balanced").fit(train_x, train_y)
        auc = summarize(val_y, clf.predict_proba(val_x)[:, 1])["auc"]
        print(f"  C={c}: val AUC {auc:.4f}")
        if auc > best_auc:
            best, best_auc = clf, auc
    return best, best_auc


def save_detector(model: CLIPDetector, clf: LogisticRegression, logits_val, y_val, path: Path):
    lin = model.head[1]
    lin.weight.data = torch.tensor(clf.coef_, dtype=torch.float32)
    lin.bias.data = torch.tensor(clf.intercept_, dtype=torch.float32)
    model.spec.temperature = fit_temperature(logits_val, y_val)
    model.save(str(path))
    return model.spec.temperature


# ----- scene: AI-generated images ---------------------------------------
def reencode(img: Image.Image, rng: random.Random | None, quality: int = 90) -> Image.Image:
    """Re-save as JPEG (randomly rescaled when rng is given).

    GenImage's real photos are JPEGs and its generated images are PNGs, so a
    detector can score well by spotting JPEG artefacts instead of generation
    (Grommelt et al., 2024, "Fake or JPEG?"). Passing every image, real and
    fake, through the same JPEG step removes that shortcut.
    """
    if rng is not None:
        s = rng.uniform(0.6, 1.0)
        w, h = img.size
        if min(w, h) * s >= 224:
            img = img.resize((round(w * s), round(h * s)), Image.Resampling.BICUBIC)
        quality = rng.randint(65, 98)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def load_genimage(split: str, shards: int, size: int):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download

    repo = "TheKernel01/Tiny-GenImage"
    prefix = "train" if split == "train" else "validation"
    files = sorted(
        f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(f"data/{prefix}-")
    )
    random.Random(0).shuffle(files)
    rng = random.Random(1)
    images, jpeg_images, labels, gens = [], [], [], []
    for f in files[:shards]:
        table = pq.read_table(hf_hub_download(repo, f, repo_type="dataset"))
        for row in table.to_pylist():
            img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
            if split == "train":
                images.append(crops_for_scene(np.asarray(reencode(img, rng)), size)[0])
            else:
                # as published, and with every image saved as JPEG quality 90
                images.append(crops_for_scene(np.asarray(img), size)[0])
                jpeg_images.append(crops_for_scene(np.asarray(reencode(img, None)), size)[0])
            labels.append(int(row["label"]))
            gens.append(GENERATORS[int(row["generator"])])
        print(f"  {f}: {len(images)} images so far", flush=True)
        del table
    return images, jpeg_images, np.array(labels), np.array(gens)


def build_scene(model: CLIPDetector, shards: int, val_shards: int):
    s = model.spec.image_size
    tr_img, _, tr_y, tr_g = load_genimage("train", shards, s)
    va_img, va_jpg, va_y, va_g = load_genimage("val", val_shards, s)
    print("train generators:", {g: int((tr_g == g).sum()) for g in GENERATORS})
    tr_x = features(model, tr_img)
    del tr_img
    va_raw_x = features(model, va_img)
    va_x = features(model, va_jpg)  # model selection and headline numbers use the JPEG set
    del va_img, va_jpg

    report = {
        "data": "Tiny-GenImage",
        "train_images": len(tr_y),
        "val_images": len(va_y),
        "debias": "all training images re-encoded as JPEG (quality 65-98, random rescale); "
        "test images re-encoded as JPEG quality 90",
    }

    # 1) generalisation: train without the held-out generators, test on them
    keep = ~np.isin(tr_g, list(HELD_OUT))
    clf, _ = fit(
        tr_x[keep], tr_y[keep], va_x[~np.isin(va_g, list(HELD_OUT))], va_y[~np.isin(va_g, list(HELD_OUT))]
    )
    p = clf.predict_proba(va_x)[:, 1]
    per_gen = {}
    for g in GENERATORS[1:]:
        m = (va_g == g) | (va_g == "Real")
        if (va_g == g).any():
            unseen = g in HELD_OUT or not (tr_g[keep] == g).any()
            per_gen[g] = {**summarize(va_y[m], p[m]), "held_out": bool(unseen)}
    report["per_generator"] = per_gen

    # 2) deployed model: all generators
    model.spec.kind = "scene"
    clf, _ = fit(tr_x, tr_y, va_x, va_y)
    logits = clf.decision_function(va_x)
    t = save_detector(model, clf, logits, va_y, OUT / "scene.pt")
    report["validation"] = summarize(va_y, 1 / (1 + np.exp(-logits / t)))
    raw = clf.decision_function(va_raw_x) / t
    report["validation_original_files"] = summarize(va_y, 1 / (1 + np.exp(-raw)))
    report["temperature"] = t
    return report


# ----- face: manipulated faces -------------------------------------------
def build_face(model: CLIPDetector, frames: int, limit: int | None):
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("dfb-data/deep-fake-detection-cropped", repo_type="dataset"))
    vids = sorted((root / "1/DFDC_Dataset").rglob("*.mp4"))
    random.Random(0).shuffle(vids)
    if limit:
        vids = vids[:limit]
    finder = FaceFinder(max_faces=1)
    crops, labels, groups = [], [], []
    for n, v in enumerate(vids):
        label = 1 if v.parent.name.lower() == "fake" else 0
        try:
            frs, _, _ = sample_frames(str(v), frames)
        except ValueError:
            continue
        for fr in frs:
            faces = finder.find(fr)
            crops.append(faces[0].crop if faces else fr)  # clips are already face-cropped
            labels.append(label)
            groups.append(n)
        if n % 200 == 0:
            print(f"  video {n}/{len(vids)}, {len(crops)} crops", flush=True)
    labels, groups = np.array(labels), np.array(groups)
    x = features(model, crops)

    # split by video, never by frame, so no video is in both train and test
    ids = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    n_test, n_val = len(ids) // 5, len(ids) // 10
    test_ids, val_ids = set(ids[:n_test]), set(ids[n_test : n_test + n_val])
    te = np.isin(groups, list(test_ids))
    va = np.isin(groups, list(val_ids))
    tr = ~(te | va)

    model.spec.kind = "face"
    clf, _ = fit(x[tr], labels[tr], x[va], labels[va])
    t = save_detector(model, clf, clf.decision_function(x[va]), labels[va], OUT / "face.pt")
    z = clf.decision_function(x[te]) / t
    p_frame = 1 / (1 + np.exp(-z))
    # video-level score: mean logit over the video's frames, as the app does
    vid_scores, vid_labels = [], []
    for g in np.unique(groups[te]):
        m = groups[te] == g
        vid_scores.append(1 / (1 + np.exp(-z[m].mean())))
        vid_labels.append(labels[te][m][0])
    return {
        "data": "DFDC face crops (dfb-data/deep-fake-detection-cropped)",
        "videos": len(ids),
        "test_videos": len(test_ids),
        "frame_level": summarize(labels[te], p_frame),
        "video_level": summarize(vid_labels, vid_scores),
        "temperature": t,
        "face_backend": finder.backend,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["scene", "face"])
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--val-shards", type=int, default=1)
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--backbone", default="openai/clip-vit-base-patch16")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = CLIPDetector.from_backbone(DetectorSpec(backbone=args.backbone)).eval()
    if args.kind == "scene":
        report = build_scene(model, args.shards, args.val_shards)
    else:
        report = build_face(model, args.frames, args.limit)
    report["method"] = "frozen CLIP ViT-B/16 + logistic regression (UnivFD-style baseline)"
    report["minutes"] = round((time.time() - t0) / 60, 1)
    (OUT / f"{args.kind}_results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
