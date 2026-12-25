// YuNet face detection (opencv/face_detection_yunet), decoding its raw outputs.
import { resizeArea } from "./pixels.js";

const SIDE = 640;

function iou(a, b) {
  const w = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
  const h = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  return (w * h) / (a[2] * a[3] + b[2] * b[3] - w * h);
}

// out: name -> Float32Array, for strides 8, 16 and 32
export function decode(out, minScore = 0.7, maxOverlap = 0.3) {
  const found = [];
  for (const s of [8, 16, 32]) {
    const cls = out[`cls_${s}`], obj = out[`obj_${s}`], box = out[`bbox_${s}`], cols = SIDE / s;
    for (let i = 0; i < cls.length; i++) {
      const clamp = (v) => Math.min(1, Math.max(0, v));
      const score = Math.sqrt(clamp(cls[i]) * clamp(obj[i]));
      if (score < minScore) continue;
      const w = Math.exp(box[i * 4 + 2]) * s, h = Math.exp(box[i * 4 + 3]) * s;
      const cx = ((i % cols) + box[i * 4]) * s, cy = (Math.floor(i / cols) + box[i * 4 + 1]) * s;
      found.push({ box: [cx - w / 2, cy - h / 2, w, h], score });
    }
  }
  found.sort((a, b) => b.score - a.score);
  return found.reduce((keep, f) => (keep.some((k) => iou(k.box, f.box) > maxOverlap) ? keep : [...keep, f]), []);
}

export async function findFaces(img, session, ort, { minSize = 40, maxFaces = 4 } = {}) {
  // never enlarged: small face crops already fill the frame
  const k = Math.min(1, SIDE / Math.max(img.width, img.height));
  const w = Math.max(1, Math.round(img.width * k)), h = Math.max(1, Math.round(img.height * k));
  const small = resizeArea(img, w, h);
  const input = new Float32Array(3 * SIDE * SIDE); // BGR, 0 to 255, padded with black
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 3; c++) {
    input[((2 - c) * SIDE + y) * SIDE + x] = small.data[(y * w + x) * 4 + c];
  }
  const res = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, SIDE, SIDE]) });
  const raw = Object.fromEntries(Object.entries(res).map(([n, t]) => [n, t.data]));
  return decode(raw)
    .map((f) => ({ score: f.score, box: f.box.map((v) => Math.trunc(v / k)) }))
    .filter((f) => Math.min(f.box[2], f.box[3]) >= minSize)
    .sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3])
    .slice(0, maxFaces);
}
