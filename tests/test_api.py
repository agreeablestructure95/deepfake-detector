import importlib
import io

import numpy as np
import pytest
from conftest import tiny_detector
from PIL import Image

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    tiny_detector("face").save(str(tmp_path / "face.pt"), full=True)
    tiny_detector("scene").save(str(tmp_path / "scene.pt"), full=True)
    monkeypatch.setenv("UNMASK_MODEL_DIR", str(tmp_path))
    monkeypatch.delenv("UNMASK_HF_REPO", raising=False)
    from app import server

    server = importlib.reload(server)
    with TestClient(server.app) as c:
        yield c


def png_bytes():
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_health(client):
    h = client.get("/api/health").json()
    assert h["ready"] and h["face_model"] and h["scene_model"]


def test_analyze_image(client):
    r = client.post("/api/analyze", files={"file": ("x.png", png_bytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    assert body["kind"] == "image" and body["scene"] is not None and 0 <= body["p_fake"] <= 1


def test_rejects_unsupported_type(client):
    r = client.post("/api/analyze", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_unreadable_image(client):
    r = client.post("/api/analyze", files={"file": ("x.png", b"not an image", "image/png")})
    assert r.status_code == 422


def test_frontend_served(client):
    assert "Examination report" in client.get("/").text
