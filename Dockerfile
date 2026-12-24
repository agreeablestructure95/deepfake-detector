# Runs on Hugging Face Spaces (Docker SDK) or any container host, CPU only.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY pyproject.toml README.md ./
COPY src src
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[app]"

COPY app app
COPY models models
RUN chown -R user /home/user/app
USER user
ENV HF_HOME=/home/user/.cache/huggingface \
    UNMASK_MODEL_DIR=/home/user/app/models \
    OMP_NUM_THREADS=2

# Fetch the CLIP backbone and face detector at build time so the app starts fast.
RUN python -c "from transformers import CLIPVisionModel as M; M.from_pretrained('openai/clip-vit-base-patch16'); \
from unmask.faces import _yunet_path; assert _yunet_path()"

EXPOSE 7860
CMD ["uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "7860"]
