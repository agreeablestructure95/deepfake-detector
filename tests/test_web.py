import torch
from transformers import CLIPVisionConfig

from unmask.model import CLIPDetector, DetectorSpec
from unmask.web import WebEncoder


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
    x = torch.rand(4, 3, 32, 32, dtype=torch.float64)
    logits, cam = m.saliency(x)
    with torch.no_grad():
        feats, web_cam = WebEncoder(m).double().eval()(x, m.head[1].weight[0])
    assert torch.allclose(feats @ m.head[1].weight[0] + m.head[1].bias, logits, atol=1e-10)
    assert cam.max() > 0
    assert torch.allclose(web_cam.view_as(cam), cam, atol=1e-7)
