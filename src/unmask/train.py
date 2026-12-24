"""Train a detector with LN-tuning.

    python -m unmask.train configs/face.yaml

Writes runs/<name>/best.pt (best validation AUC, with the fitted temperature)
and runs/<name>/history.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .calibration import fit_temperature
from .data import ImageFolderDataset, balanced_sampler, list_split
from .metrics import summarize
from .model import CLIPDetector, DetectorSpec


def collect(dirs, size, train, mode):
    items = []
    for d in dirs:
        items += list_split(d)
    return items, ImageFolderDataset(items, size=size, train=train, mode=mode)


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())

    torch.manual_seed(cfg.get("seed", 0))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(cfg.get("out", f"runs/{cfg['kind']}"))
    out.mkdir(parents=True, exist_ok=True)

    spec = DetectorSpec(backbone=cfg["backbone"], image_size=cfg.get("image_size", 224), kind=cfg["kind"])
    model = CLIPDetector.from_backbone(spec).to(device)
    groups = model.ln_tuning()
    lrs = {"layernorm": cfg.get("lr_layernorm", 1e-4), "head": cfg.get("lr_head", 1e-3)}
    for g in groups:
        g["lr"] = lrs[g["name"]]
    opt = torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.01))

    train_items, train_ds = collect(cfg["train_dirs"], spec.image_size, True, spec.kind)
    _, val_ds = collect(cfg["val_dirs"], spec.image_size, False, spec.kind)
    bs, nw = cfg.get("batch_size", 64), cfg.get("num_workers", 4)
    steps = cfg.get("steps_per_epoch") or math.ceil(len(train_ds) / bs)
    sampler = torch.utils.data.WeightedRandomSampler(
        balanced_sampler(train_items).weights, num_samples=steps * bs, replacement=True
    )
    train_dl = DataLoader(train_ds, bs, sampler=sampler, num_workers=nw, pin_memory=True, drop_last=True)
    val_dl = DataLoader(val_ds, bs * 2, num_workers=nw, pin_memory=True)

    epochs = cfg.get("epochs", 5)
    total = epochs * steps
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[g["lr"] for g in groups], total_steps=total, pct_start=0.1
    )
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} trainable_params={trainable:,}")

    best_auc, history = -1.0, []
    for epoch in range(epochs):
        model.train()
        t0, running = time.time(), 0.0
        for step, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running / (step + 1):.4f}", flush=True)

        logits, labels = predict(model, val_dl, device)
        stats = summarize(labels, 1 / (1 + np.exp(-logits)))
        stats.update(epoch=epoch, train_loss=running / steps, minutes=(time.time() - t0) / 60)
        history.append(stats)
        print(json.dumps(stats), flush=True)
        if stats.get("auc", 0) > best_auc:
            best_auc = stats["auc"]
            model.spec.temperature = fit_temperature(logits, labels)
            model.save(str(out / "best.pt"))
            print(f"saved best (auc={best_auc:.4f}, T={model.spec.temperature:.3f})")
        (out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
