import torch
from transformers import CLIPVisionConfig

from unmask.model import CLIPDetector, DetectorSpec
from unmask.web import WebEncoder, norm_weights


def test_hand_written_gradcam_matches_autograd():
    torch.manual_seed(0)
    cfg = CLIPVisionConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        image_size=32,
        patch_size=8,
    )
    m = CLIPDetector.from_config(cfg, DetectorSpec(image_size=32)).double().eval()
    other = CLIPDetector.from_config(cfg, DetectorSpec(image_size=32)).double().eval()
    other.load_state_dict(m.state_dict())
    with torch.no_grad():  # another detector on the same encoder, with its own norm layers
        for p in (q for n in m.vision.modules() if isinstance(n, torch.nn.LayerNorm) for q in n.parameters()):
            p.add_(0.1 * torch.randn_like(p))
    x = torch.rand(4, 3, 32, 32, dtype=torch.float64)
    logits, cam = m.saliency(x)
    with torch.no_grad():
        feats, web_cam = WebEncoder(other).double().eval()(x, m.head[1].weight[0], norm_weights(m))
    assert torch.allclose(feats @ m.head[1].weight[0] + m.head[1].bias, logits, atol=1e-10)
    assert cam.max() > 0
    assert torch.allclose(web_cam.view_as(cam), cam, atol=1e-7)
