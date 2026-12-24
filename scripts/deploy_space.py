"""Upload this repo to a Hugging Face Space (used by the deploy workflow)."""

import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

FRONT = """---
title: Unmask
emoji: 🔍
colorFrom: gray
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Check photos and videos for face swaps and AI generation
---

Source, training code and results: https://github.com/agreeablestructure95/deepfake-detector
"""

KEEP = ["Dockerfile", ".dockerignore", "pyproject.toml", "src", "app", "models"]


def main():
    space = os.environ["HF_SPACE"]
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as tmp:
        for name in KEEP:
            src = root / name
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, Path(tmp) / name)
        (Path(tmp) / "README.md").write_text(FRONT)
        api.upload_folder(
            folder_path=tmp,
            repo_id=space,
            repo_type="space",
            commit_message="Deploy from GitHub",
            delete_patterns=["*"],
            ignore_patterns=["**/__pycache__/**"],
        )
    print(f"Deployed to https://huggingface.co/spaces/{space}")


if __name__ == "__main__":
    main()
