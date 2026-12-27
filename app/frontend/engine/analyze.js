// Port of src/unmask/pipeline.py: the same signals, combined the same way.
import { crop, resizeArea, resizeCubic, round, sceneBoxes, squareBox, toTensor } from "./pixels.js";
import { findFaces } from "./faces.js";

export const LOW = 0.35, HIGH = 0.65;
const sigmoid = (z) => 1 / (1 + Math.exp(-z));
const verdict = (p) => (p >= HIGH ? "likely_manipulated" : p <= LOW ? "likely_authentic" : "inconclusive");
const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

export class Analyzer {
  // norms: the encoder's LayerNorm weights, first the face detector's, then the scene detector's.
  constructor({ ort, encoder, faces, heads, norms = new Float32Array(0) }) {
    const half = norms.length / 2;
    Object.assign(this, { ort, encoder, faces, heads, norms: { face: norms.slice(0, half), scene: norms.slice(half) } });
  }

  // images: size x size crops. Returns a logit and a heatmap for each.
  async run(kind, images, onStep = () => {}) {
    const { size, [kind]: head } = this.heads, out = [];
    const weight = Float32Array.from(head.weight), grid = size / 16;
    for (const img of images) { // one at a time keeps memory low on phones
      const { features, cam } = await this.encoder.run({
        image: new this.ort.Tensor("float32", toTensor([img], size), [1, 3, size, size]),
        head: new this.ort.Tensor("float32", weight, [weight.length]),
        norms: new this.ort.Tensor("float32", this.norms[kind], [this.norms[kind].length]),
      });
      const logit = weight.reduce((z, w, i) => z + w * features.data[i], head.bias);
      const heatmap = Array.from({ length: grid }, (_, y) => Array.from(cam.data.subarray(y * grid, (y + 1) * grid)));
      out.push({ logit, heatmap });
      onStep();
    }
    return out;
  }

  judge(kind, logit) {
    const p_fake = sigmoid(logit / this.heads[kind].temperature);
    return { logit, p_fake, verdict: verdict(p_fake) };
  }

  async faceCrops(img, maxFaces) {
    const found = await findFaces(img, this.faces, this.ort, { maxFaces });
    return found.map((f) => {
      const box = squareBox(f.box, img.width, img.height);
      return { box, detector_score: f.score, image: resizeArea(crop(img, ...box), this.heads.size, this.heads.size) };
    });
  }

  sceneCrops(img) {
    const { size } = this.heads, k = size / Math.min(img.width, img.height);
    if (k > 1) img = resizeCubic(img, Math.max(size, round(img.width * k)), Math.max(size, round(img.height * k)));
    return sceneBoxes(img.width, img.height, size).map((b) => crop(img, ...b));
  }

  async image(img, onProgress = () => {}) {
    const t0 = performance.now();
    const crops = await this.faceCrops(img, 4), scenes = this.sceneCrops(img);
    let done = 0;
    const step = () => onProgress(++done / (crops.length + scenes.length));
    const scored = await this.run("face", crops.map((c) => c.image), step);
    const faces = scored.map((s, i) => ({ box: crops[i].box, detector_score: crops[i].detector_score, ...this.judge("face", s.logit), heatmap: s.heatmap }));
    const scene = { ...this.judge("scene", mean((await this.run("scene", scenes, step)).map((s) => s.logit))), crops: scenes.length };
    const p_fake = Math.max(scene.p_fake, ...faces.map((f) => f.p_fake));
    return {
      kind: "image", status: "ok", p_fake, verdict: verdict(p_fake), deciding_signal: p_fake === scene.p_fake ? "scene" : "face",
      faces, scene, size: [img.width, img.height], elapsed_ms: performance.now() - t0,
    };
  }

  // One video frame: up to two faces.
  async frame(img) {
    const crops = await this.faceCrops(img, 2);
    const scored = await this.run("face", crops.map((c) => c.image));
    return scored.map((s, i) => ({ box: crops[i].box, ...this.judge("face", s.logit), heatmap: s.heatmap }));
  }

  // The mean logit over all face crops decides, so one odd frame cannot.
  summary(kind, logits) { return this.judge(kind, mean(logits)); }
}
