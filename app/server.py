"""Web API for Unmask, for people who host it themselves.

    uvicorn app.server:app --port 7860

Model files are read from $UNMASK_MODEL_DIR (default: ./models): face.pt,
scene.pt and the results JSON files. If $UNMASK_HF_REPO is set and a file
is missing locally, it is downloaded from that Hugging Face model repo.
Uploads are analysed in memory or a temporary file and never stored.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from unmask.faces import FaceFinder
from unmask.media import load_image
from unmask.model import CLIPDetector
from unmask.pipeline import Analyzer

ROOT = Path(__file__).parent
MODEL_DIR = Path(os.environ.get("UNMASK_MODEL_DIR", ROOT.parent / "models"))
HF_REPO = os.environ.get("UNMASK_HF_REPO")
IMAGE_MAX_MB, VIDEO_MAX_MB = 20, 60
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
VIDEO_TYPES = {"video/mp4", "video/quicktime", "video/webm", "video/x-matroska", "video/x-msvideo"}


def _file(name: str) -> Path | None:
    local = MODEL_DIR / name
    if local.exists():
        return local
    if HF_REPO:
        try:
            from huggingface_hub import hf_hub_download

            return Path(hf_hub_download(HF_REPO, name))
        except Exception:
            return None
    return None


class State:
    analyzer: Analyzer | None = None
    error: str | None = None
    lock = threading.Lock()


def load_models() -> None:
    face, scene = _file("face.pt"), _file("scene.pt")
    try:
        State.analyzer = Analyzer(
            face_model=CLIPDetector.load(str(face)) if face else None,
            scene_model=CLIPDetector.load(str(scene)) if scene else None,
            finder=FaceFinder(),
        )
    except ValueError:
        State.error = "No trained model files were found. See the README to train or download them."


@asynccontextmanager
async def lifespan(_app):
    load_models()
    yield


app = FastAPI(title="Unmask", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)


@app.get("/api/health")
def health():
    a = State.analyzer
    return {
        "ready": a is not None,
        "error": State.error,
        "face_model": bool(a and a.face_model),
        "scene_model": bool(a and a.scene_model),
        "face_detector": a.finder.backend if a else None,
    }


@app.get("/api/model-card")
def model_card():
    card = {}
    for kind in ("face", "scene"):
        p = _file(f"{kind}_results.json")
        card[kind] = json.loads(p.read_text()) if p else None
    return card


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    if State.analyzer is None:
        raise HTTPException(503, State.error or "The models are still loading. Try again in a minute.")
    ctype = (file.content_type or "").lower()
    name = (file.filename or "").lower()
    is_video = ctype in VIDEO_TYPES or name.endswith((".mp4", ".mov", ".webm", ".mkv", ".avi"))
    is_image = ctype in IMAGE_TYPES or name.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
    if not (is_video or is_image):
        raise HTTPException(415, "Upload a JPEG, PNG or WebP photo, or an MP4, MOV or WebM video.")

    limit = (VIDEO_MAX_MB if is_video else IMAGE_MAX_MB) * 2**20
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"Files must be under {VIDEO_MAX_MB if is_video else IMAGE_MAX_MB} MB.")

    with State.lock:  # one analysis at a time keeps a small CPU server responsive
        if is_video:
            suffix = Path(name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
                tmp.write(data)
                tmp.flush()
                try:
                    result = State.analyzer.analyze_video(tmp.name)
                except ValueError as e:
                    raise HTTPException(422, str(e)) from e
        else:
            try:
                rgb = load_image(data)
            except Exception as e:
                raise HTTPException(422, "That file could not be read as an image.") from e
            result = State.analyzer.analyze_image(rgb)
    return JSONResponse(result)


# The static page that GitHub Pages serves. It runs the models in the browser;
# build them first with scripts/export_web.py.
app.mount("/", StaticFiles(directory=ROOT / "frontend", html=True), name="frontend")
