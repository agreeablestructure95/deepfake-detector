import json

import pytest
from conftest import tiny_detector

ort = pytest.importorskip("onnxruntime")


def test_onnx_int8_export_matches_pytorch(tmp_path):
    from unmask import export as ex

    ckpt = tmp_path / "m.pt"
    tiny_detector().save(str(ckpt), full=True)
    ex.main([str(ckpt), "--out", str(tmp_path / "onnx"), "--samples", "8"])
    report = json.loads((tmp_path / "onnx" / "benchmark.json").read_text())
    assert (tmp_path / "onnx" / "model.int8.onnx").exists()
    assert report["max_probability_change"] < 0.1
