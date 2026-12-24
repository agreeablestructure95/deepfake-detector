"""CLIP-based real/fake classifier.

The backbone is a CLIP ViT image encoder. During training only its LayerNorm
parameters and a linear head are updated ("LN-tuning"). Keeping the rest of
CLIP frozen preserves its general visual features, which is what lets
CLIP-based detectors generalise to manipulation methods they never saw in
training (see Ojha et al., CVPR 2023; Cozzolino et al., CVPRW 2024).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from transformers import CLIPVisionConfig, CLIPVisionModel

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@dataclass
class DetectorSpec:
    """What a checkpoint needs to rebuild its model."""

    backbone: str = "openai/clip-vit-base-patch16"
    image_size: int = 224
    temperature: float = 1.0  # set by calibration after training
    kind: str = "face"  # "face" (manipulated faces) or "scene" (AI-generated images)


class CLIPDetector(nn.Module):
    def __init__(self, vision: CLIPVisionModel, spec: DetectorSpec):
        super().__init__()
        self.spec = spec
        self.vision = vision
        hidden = vision.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(hidden, 1))
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1), persistent=False)

    # ----- construction -------------------------------------------------
    @classmethod
    def from_backbone(cls, spec: DetectorSpec) -> CLIPDetector:
        """Load pretrained CLIP weights (downloads from the Hugging Face Hub)."""
        vision = CLIPVisionModel.from_pretrained(spec.backbone)
        return cls(vision, spec)

    @classmethod
    def from_config(cls, config: CLIPVisionConfig, spec: DetectorSpec) -> CLIPDetector:
        """Randomly initialised model, used by tests and offline smoke checks."""
        return cls(CLIPVisionModel(config), spec)

    @classmethod
    def load(cls, path: str, map_location: str = "cpu") -> CLIPDetector:
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        spec = DetectorSpec(**ckpt["spec"])
        if ckpt.get("delta"):
            # Only the tuned weights were saved: start from the public CLIP
            # backbone and overwrite its LayerNorms and the head.
            model = cls.from_backbone(spec)
            missing = model.load_state_dict(ckpt["state_dict"], strict=False)
            if missing.unexpected_keys:
                raise ValueError(f"Checkpoint does not match the backbone: {missing.unexpected_keys[:3]}")
        else:
            model = cls.from_config(CLIPVisionConfig(**ckpt["vision_config"]), spec)
            model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model

    def tuned_keys(self) -> set[str]:
        keys = {f"head.{k}" for k in self.head.state_dict()}
        for name, module in self.vision.named_modules():
            if isinstance(module, nn.LayerNorm):
                keys |= {f"vision.{name}.{k}" for k in module.state_dict()}
        return keys

    def save(self, path: str, full: bool = False) -> None:
        """Save the detector.

        By default only the LayerNorm and head weights are stored (well under
        1 MB); the frozen backbone is re-downloaded by name when loading.
        Pass full=True for a self-contained file, e.g. for offline use.
        """
        state = self.state_dict()
        if not full:
            keep = self.tuned_keys()
            state = {k: v for k, v in state.items() if k in keep}
        torch.save(
            {
                "spec": vars(self.spec),
                "vision_config": self.vision.config.to_dict(),
                "state_dict": state,
                "delta": not full,
            },
            path,
        )

    # ----- training setup -----------------------------------------------
    def ln_tuning(self) -> list[dict]:
        """Freeze everything except LayerNorms and the head; return param groups."""
        for p in self.parameters():
            p.requires_grad = False
        norms = []
        for module in self.vision.modules():
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad = True
                    norms.append(p)
        for p in self.head.parameters():
            p.requires_grad = True
        return [
            {"params": norms, "name": "layernorm"},
            {"params": list(self.head.parameters()), "name": "head"},
        ]

    # ----- inference ----------------------------------------------------
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """x: float tensor in [0, 1], shape (B, 3, H, W)."""
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one raw logit per image (positive means fake)."""
        out = self.vision(pixel_values=self.normalize(x))
        return self.head(out.pooler_output).squeeze(-1)

    def saliency(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Grad-CAM over the patch tokens entering the last transformer block.

        Returns (logits, heatmaps) where heatmaps has shape (B, grid, grid),
        scaled to [0, 1] per image. High values mark regions that pushed the
        prediction towards "fake".
        """
        was_training = self.training
        self.eval()
        with torch.enable_grad():
            out = self.vision(pixel_values=self.normalize(x), output_hidden_states=True)
            tokens = out.hidden_states[-2]
            tokens.retain_grad()
            logits = self.head(out.pooler_output).squeeze(-1)
            logits.sum().backward()
            grads = tokens.grad[:, 1:]  # drop CLS
            acts = tokens[:, 1:]
            cam = torch.relu((grads * acts).sum(-1)).detach()
        grid = int(cam.shape[1] ** 0.5)
        cam = cam.view(-1, grid, grid)
        flat = cam.view(cam.shape[0], -1)
        lo = flat.min(1).values.view(-1, 1, 1)
        hi = flat.max(1).values.view(-1, 1, 1)
        cam = (cam - lo) / (hi - lo).clamp_min(1e-8)
        self.zero_grad(set_to_none=True)
        self.train(was_training)
        return logits.detach(), cam
