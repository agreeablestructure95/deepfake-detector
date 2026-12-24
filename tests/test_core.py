import numpy as np
import torch
from conftest import FixedFinder, NoFaces, tiny_detector

from unmask.calibration import HIGH, LOW, fit_temperature, verdict
from unmask.media import crops_for_scene, to_tensor_batch
from unmask.metrics import summarize
from unmask.model import CLIPDetector
from unmask.pipeline import Analyzer


def test_ln_tuning_trains_only_norms_and_head():
    m = tiny_detector()
    groups = m.ln_tuning()
    trainable = {n for n, p in m.named_parameters() if p.requires_grad}
    assert trainable and all("norm" in n or n.startswith("head") for n in trainable)
    assert sum(len(g["params"]) for g in groups) == len(trainable)


def test_forward_and_saliency_shapes():
    m = tiny_detector()
    x = torch.rand(3, 3, 64, 64)
    assert m(x).shape == (3,)
    logits, cam = m.saliency(x)
    assert logits.shape == (3,) and cam.shape == (3, 4, 4)
    assert float(cam.min()) >= 0 and float(cam.max()) <= 1


def test_checkpoint_round_trip(tmp_path):
    m = tiny_detector(temperature=1.7)
    path = str(tmp_path / "m.pt")
    m.save(path, full=True)
    back = CLIPDetector.load(path)
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), back(x), atol=1e-6)
    assert back.spec.temperature == 1.7


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 2000)
    # logits that rank correctly but are 4x too confident
    logits = (labels * 2 - 1) * 4.0 + rng.normal(0, 4.0, 2000)
    t = fit_temperature(logits, labels)
    assert t > 1.5


def test_verdict_bands():
    assert verdict(LOW - 0.01) == "likely_authentic"
    assert verdict(0.5) == "inconclusive"
    assert verdict(HIGH + 0.01) == "likely_manipulated"


def test_metrics():
    s = summarize([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert s["auc"] == 1.0 and s["accuracy"] == 1.0 and s["eer"] == 0.0


def test_scene_crops_keep_native_scale(image):
    crops = crops_for_scene(image, 224)
    assert len(crops) == 5 and all(c.shape == (224, 224, 3) for c in crops)
    small = crops_for_scene(image[:100, :100], 224)
    assert len(small) == 5 and small[0].shape == (224, 224, 3)
    assert to_tensor_batch(crops, 64).shape == (5, 3, 64, 64)


def test_analyze_image_with_face_and_scene(image):
    a = Analyzer(face_model=tiny_detector(), scene_model=tiny_detector("scene"), finder=FixedFinder())
    r = a.analyze_image(image)
    assert r["status"] == "ok" and len(r["faces"]) == 1 and r["scene"]["crops"] == 5
    assert r["p_fake"] == max(r["faces"][0]["p_fake"], r["scene"]["p_fake"])
    assert np.array(r["faces"][0]["heatmap"]).shape == (4, 4)


def test_analyze_image_without_signal(image):
    r = Analyzer(face_model=tiny_detector(), finder=NoFaces()).analyze_image(image)
    assert r["status"] == "no_signal"


def test_analyze_video(video):
    a = Analyzer(face_model=tiny_detector(), finder=FixedFinder(), video_frames=8)
    r = a.analyze_video(video)
    assert r["status"] == "ok" and r["frames_analyzed"] == 8 and len(r["timeline"]) == 8
    assert r["keyframe"]["image"] and np.array(r["keyframe"]["heatmap"]).shape == (4, 4)


def test_video_falls_back_to_scene_model(video):
    a = Analyzer(
        face_model=tiny_detector(), scene_model=tiny_detector("scene"), finder=NoFaces(), video_frames=8
    )
    r = a.analyze_video(video)
    assert r["status"] == "ok" and r["deciding_signal"] == "scene"


def test_delta_checkpoint_stores_only_tuned_weights(tmp_path):
    m = tiny_detector()
    path = tmp_path / "d.pt"
    m.save(str(path))
    ckpt = torch.load(path, weights_only=False)
    assert ckpt["delta"] and set(ckpt["state_dict"]) == m.tuned_keys()
    assert all("norm" in k or k.startswith("head") for k in ckpt["state_dict"])
