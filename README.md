# Unmask

**Check a photo or video for face swaps and AI generation, and see where the evidence is.**

Unmask runs two CLIP-based detectors: one for manipulated faces (face swaps, reenactment) and one for images made by generators such as Stable Diffusion and Midjourney. Every result comes with a calibrated probability, a heatmap of the regions that drove the decision, and an honest "inconclusive" when the evidence is weak.

**[Try it live](https://agreeablestructure95.github.io/deepfake-detector/)**: the models run in your browser, so your photo or video is never uploaded.

![Unmask examining a Stable Diffusion image](docs/screenshot.png)

## Results

All numbers are on data the models never saw during training.

**Face swaps**: 658 held-out DFDC videos (313 fake), split by video so no clip appears in both training and test.

| Level | AUC | Accuracy | Equal error rate |
|---|---|---|---|
| Per video (3 frames averaged) | **0.961** | 90.4% | 10.0% |
| Per frame | 0.925 | 85.0% | 15.1% |

**AI-generated images**: GenImage, one row per generator, each scored against real photos.

| Generator | AUC | Accuracy |
|---|---|---|
| ADM (guided diffusion) | 0.937 | 87.3% |
| **BigGAN**, never seen in training | 0.889 | 85.3% |
| GLIDE | 0.990 | 88.9% |
| **Midjourney**, never seen in training | 0.888 | 85.7% |
| Stable Diffusion 1.5 | 0.949 | 87.3% |
| VQDM | 0.943 | 87.5% |
| Wukong | 0.912 | 86.0% |
| **All generators** | **0.939** | 86.7% |

Every test image is saved as JPEG (quality 90) before scoring, so file format gives nothing away; 1750 test images, half real. Equal error rate overall: 13.3%.

The per-generator rows come from a model trained without BigGAN and Midjourney. The model in the app uses the same recipe with every generator in training, and the last row is its score.

These come from the CPU baseline described below: a frozen CLIP encoder with one trained linear layer per detector. The GPU training path (v2) is in [`kaggle/train_v2.ipynb`](kaggle/train_v2.ipynb).

## How it works

1. **Find faces.** OpenCV's YuNet locates up to four faces, cropped with a 30% margin so the jawline and hairline, where face swaps usually break, stay in view.
2. **Score faces.** A CLIP ViT-B/16 image encoder feeds a linear head trained on face-swap videos. For video, up to 24 frames (12 in the browser) are sampled and their logits averaged, so one odd frame cannot decide the outcome.
3. **Score the whole image.** A second head looks at five 224 px crops taken at native resolution. Resizing a photo destroys the faint high-frequency traces generators leave, so the scene model never sees a resized copy.
4. **Calibrate and combine.** Each head is temperature-scaled on validation data (Guo et al., 2017). The report leads with the most suspicious signal and calls a file manipulated only above 65%.
5. **Explain.** Grad-CAM over the patch tokens entering the last transformer block shows which parts of the face pushed the score towards "fake".

### Why CLIP

Detectors trained from scratch tend to memorise the artefacts of the generators in their training set and collapse on new ones. CLIP's general-purpose features transfer much better: a linear classifier on frozen CLIP features is a strong baseline for unseen generators (Ojha et al., CVPR 2023), and tuning only CLIP's LayerNorm parameters improves on it while keeping that generality (Cozzolino et al., CVPRW 2024). Unmask uses the first as its CPU baseline and the second for GPU training.

### Engineering details

- **Grad-CAM without autograd.** Browsers cannot run backpropagation through an ONNX model. The heatmap only needs the gradient through CLIP's last block, so `src/unmask/web.py` derives it by hand and puts it in the exported graph. A test checks it against PyTorch autograd to 1e-7.
- **One download, two detectors.** Both heads sit on the same frozen encoder, so the browser loads it once and takes the head as an input.
- **8-bit storage, 32-bit arithmetic.** Standard dynamic quantisation shrank the model to 96 MB but moved scores by about one logit, enough to flip verdicts. Storing only the weights as int8, with a scale per block of 64, and expanding them at start-up keeps scores within about 0.1 logit at 101 MB. On the full held-out sets it scores the same as the original: 0.961 AUC per video, 0.926 per frame and 0.939 on generated images.
- **Tiny checkpoints.** Only the trainable weights are saved (178 KB per detector); the frozen backbone is fetched by name.
- **Robustness training (GPU path).** Random JPEG recompression, blur and resizing during training, so the detector does not learn to spot compression differences instead of manipulation.
- **Leak-free evaluation.** Video datasets are split by video, never by frame, and two GenImage generators are held out of training completely.
- **Two shortcuts, found and removed.** The first scene model scored 0.98 AUC, yet it called a real photo fake and a Stable Diffusion image real once they were saved differently. Two things were going on:
  - GenImage's real photos are JPEGs and its generated images are PNGs, so the model had learned "JPEG artefacts mean real" (the bias described by Grommelt et al., 2024). Training now re-encodes every image, real and fake, as JPEG at random quality and scale, and the headline numbers are measured with every test image saved as JPEG.
  - My own preprocessing downscaled images larger than 448 px. Generated images are usually 512 px and the real ones smaller, so "slightly smoothed" had become a sign of "fake", and any large real photo looked generated. The scene model now only ever sees native-resolution crops.

  The honest numbers are lower than the first ones, and they are the ones reported here.
- **Edge export.** `unmask.export` produces ONNX and INT8 models and reports size, CPU latency and the probability drift introduced by quantisation.

## Run it

The browser version, as published:

```bash
pip install -e ".[export]"
python scripts/export_web.py                        # builds app/frontend/model
python -m http.server 7860 -d app/frontend          # open http://localhost:7860
node --test tests/js/*.test.mjs                     # browser image handling against OpenCV
```

As an API you host, with the Python pipeline:

```bash
pip install -e ".[app]"
uvicorn app.server:app --port 7860
curl -s localhost:7860/api/analyze -F file=@photo.jpg
```

From Python:

```python
from unmask import Analyzer, CLIPDetector
from unmask.media import load_image

analyzer = Analyzer(
    face_model=CLIPDetector.load("models/face.pt"),
    scene_model=CLIPDetector.load("models/scene.pt"),
)
result = analyzer.analyze_image(load_image(open("photo.jpg", "rb").read()))
print(result["verdict"], result["p_fake"])
```

## Train it

**CPU baseline (no GPU needed, about an hour on two cores):**

```bash
python scripts/build_baseline.py face  --frames 3
python scripts/build_baseline.py scene --shards 2 --val-shards 1
```

**v2 on a GPU:** open [`kaggle/train_v2.ipynb`](kaggle/train_v2.ipynb) on Kaggle, enable a GPU and choose *Run all*. It prepares the data, LN-tunes CLIP ViT-L/14 for both detectors, evaluates on held-out sets, exports INT8 models and uploads the results to the Hugging Face Hub.

Any folder of `real/` and `fake/` images works as training data: see `configs/` and `python -m unmask.train --help`.

## Deploy it

Every push to `main` runs `.github/workflows/pages.yml`: it builds the browser model from the public CLIP weights and the checkpoints in `models/`, checks its scores against the original, and publishes `app/frontend` to GitHub Pages. The `Dockerfile` runs the API on any container host.

## Project layout

```
src/unmask/      model, face finding, calibration, pipeline, training, evaluation, export
app/frontend/    the web interface and browser engine (static)
app/server.py    optional FastAPI service
scripts/         CPU baseline, dataset preparation, browser export
kaggle/          GPU training notebook
configs/         training configurations
tests/           unit and API tests (run offline with tiny models)
```

## Limits

- A score is evidence, not proof. Heavy compression, beauty filters, screenshots of screens and brand-new generators can all mislead it.
- The face model has seen one dataset family (DFDC), whose face crops are small (around 112 px). It may be less reliable on high-resolution portraits, and cross-dataset results on FaceForensics++ and Celeb-DF, on the roadmap, are usually lower than in-domain numbers.
- It does not examine audio, and it cannot tell a malicious deepfake from a consensual edit.

Use it to decide what deserves a closer look, never as the only basis for an accusation.

## Roadmap

- [x] CPU baseline for faces and generated images, with calibrated scores and heatmaps
- [ ] v2: LN-tuned CLIP ViT-L/14 trained on a GPU
- [ ] Cross-dataset evaluation on FaceForensics++ and Celeb-DF v2
- [ ] Temporal model for video instead of frame averaging
- [ ] Audio deepfake detection

## Data and licences

- Code: MIT.
- [GenImage](https://github.com/GenImage-Dataset/GenImage) (Zhu et al., NeurIPS 2023), via the [Tiny-GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) subset: CC BY-NC-SA 4.0. The scene model and the sample images inherit its non-commercial terms.
- Face crops from the [Deepfake Detection Challenge](https://ai.meta.com/datasets/dfdc/) (Dolhansky et al., 2020), via [dfb-data/deep-fake-detection-cropped](https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped): research use.
- [CLIP](https://huggingface.co/openai/clip-vit-base-patch16) (Radford et al., 2021) and [YuNet](https://huggingface.co/opencv/face_detection_yunet) (OpenCV Zoo).

## References

- Ojha, Li and Lee. *Towards Universal Fake Image Detectors that Generalize Across Generative Models.* CVPR 2023.
- Cozzolino et al. *Raising the Bar of AI-generated Image Detection with CLIP.* CVPR Workshops 2024.
- Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
- Grommelt et al. *Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets.* 2024.
- Zhu et al. *GenImage: A Million-Scale Benchmark for Detecting AI-Generated Image.* NeurIPS 2023.

---

Built by [Siddharth T. Selvan](https://www.linkedin.com/in/siddharth-thamarai-selvan-443687273/), with AI pair-programming assistance (Claude). Design decisions, experiments and results are documented above and in the commit history.
