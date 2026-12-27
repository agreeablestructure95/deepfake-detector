"""One ONNX model for the browser: features and Grad-CAM in a single pass.

Both deployed detectors share CLIP's encoder and differ only in a linear head
and in the encoder's LayerNorm weights, 0.05% of the total. Both are inputs
here, so the browser downloads the encoder once and one session serves both.

Browsers have no autograd. Grad-CAM here only needs the gradient of the logit
with respect to the patch tokens entering the last transformer block, and
those tokens reach the logit by one route: the keys and values that the class
token attends to. That gradient is short enough to write out by hand, so it is
part of the graph. tests/test_web.py checks it against autograd.
"""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from .model import CLIPDetector


def layernorm_backward(ln: GivenNorm, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Gradient with respect to x, given the gradient g with respect to ln(x)."""
    centred = x - x.mean(-1, keepdim=True)
    sigma = torch.sqrt((centred * centred).mean(-1, keepdim=True) + ln.eps)
    xhat = centred / sigma
    u = g * ln.weight
    return (u - u.mean(-1, keepdim=True) - xhat * (u * xhat).mean(-1, keepdim=True)) / sigma


class GivenNorm(nn.Module):
    """A LayerNorm whose weight and bias are handed over on every call."""

    def __init__(self, ln: nn.LayerNorm):
        super().__init__()
        self.shape, self.eps = tuple(ln.normalized_shape), ln.eps
        self.weight = self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, self.shape, self.weight, self.bias, self.eps)


def norm_weights(detector: CLIPDetector) -> torch.Tensor:
    """Every LayerNorm weight and bias of the encoder, end to end."""
    norms = [m for m in detector.vision.modules() if isinstance(m, nn.LayerNorm)]
    return torch.cat([torch.cat([m.weight, m.bias]) for m in norms]).detach()


class WebEncoder(nn.Module):
    """(pixels, head, norms) -> (features, cam). Logit = features @ head + bias."""

    def __init__(self, detector: CLIPDetector):
        super().__init__()
        v = copy.deepcopy(detector.vision)
        for parent in list(v.modules()):
            for name, m in list(parent.named_children()):
                if isinstance(m, nn.LayerNorm):
                    setattr(parent, name, GivenNorm(m))
        self.given = [m for m in v.modules() if isinstance(m, GivenNorm)]
        self.v = getattr(v, "vision_model", v)
        self.register_buffer("mean", detector.mean.clone())
        self.register_buffer("std", detector.std.clone())
        self.heads = v.config.num_attention_heads

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        b, n, d = t.shape
        return t.reshape(b, n, self.heads, d // self.heads).transpose(1, 2)  # b, heads, n, dim

    def forward(self, image: torch.Tensor, head: torch.Tensor, norms: torch.Tensor):
        v, d = self.v, int(head.shape[0])
        for i, m in enumerate(self.given):
            m.weight, m.bias = norms[2 * i * d : (2 * i + 1) * d], norms[(2 * i + 1) * d : (2 * i + 2) * d]
        norm = getattr(v, "pre_layrnorm", None) or v.pre_layernorm
        x = norm(v.embeddings((image - self.mean) / self.std))
        layers = v.encoder.layers
        for layer in layers[:-1]:
            h = layer(x, None)
            x = h[0] if isinstance(h, tuple) else h

        # last block, class token only: nothing else reaches the logit
        last, attn = layers[-1], layers[-1].self_attn
        a = last.layer_norm1(x)
        q, k, val = (
            self._split(attn.q_proj(a[:, :1])),
            self._split(attn.k_proj(a)),
            self._split(attn.v_proj(a)),
        )
        scale = 1 / math.sqrt(q.shape[-1])
        w = torch.softmax(q @ k.transpose(-1, -2) * scale, dim=-1)  # b, heads, 1, n
        o = (w @ val).transpose(1, 2).flatten(2)
        y = x[:, :1] + attn.out_proj(o)
        m = last.layer_norm2(y)
        h1 = last.mlp.fc1(m)
        z = y + last.mlp.fc2(last.mlp.activation_fn(h1))
        features = v.post_layernorm(z)[:, 0]

        # and back again
        g = layernorm_backward(v.post_layernorm, z, head.reshape(1, 1, -1))
        s = torch.sigmoid(1.702 * h1)  # CLIP's quick GELU: h * sigmoid(1.702 h)
        dgelu = s + 1.702 * h1 * s * (1 - s)
        gm = ((g @ last.mlp.fc2.weight) * dgelu) @ last.mlp.fc1.weight
        g = g + layernorm_backward(last.layer_norm2, y, gm)
        go = self._split(g @ attn.out_proj.weight)  # b, heads, 1, dim
        gv = w.transpose(-1, -2) @ go  # b, heads, n, dim
        gw = go @ val.transpose(-1, -2)
        gs = w * (gw - (w * gw).sum(-1, keepdim=True))
        gk = gs.transpose(-1, -2) @ q * scale
        ga = (
            gv.transpose(1, 2).flatten(2) @ attn.v_proj.weight
            + gk.transpose(1, 2).flatten(2) @ attn.k_proj.weight
        )
        gx = layernorm_backward(last.layer_norm1, x, ga)
        cam = torch.relu((gx * x).sum(-1))[:, 1:]
        lo, hi = cam.amin(1, keepdim=True), cam.amax(1, keepdim=True)
        return features, (cam - lo) / (hi - lo).clamp_min(1e-8)
