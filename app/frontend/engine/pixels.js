// Image geometry, matching the Python pipeline pixel for pixel where the
// score depends on it. Images are {data: RGBA bytes, width, height}.

export function crop(img, x, y, w, h) {
  const out = new Uint8ClampedArray(w * h * 4);
  for (let r = 0; r < h; r++) {
    const from = ((y + r) * img.width + x) * 4;
    out.set(img.data.subarray(from, from + w * 4), r * w * 4);
  }
  return { data: out, width: w, height: h };
}

// How much each source pixel adds to each output pixel along one axis, as in
// OpenCV's INTER_AREA: box average when shrinking, linear when enlarging.
function axis(from, to) {
  const scale = from / to, spans = [];
  for (let i = 0; i < to; i++) {
    if (scale < 1) {
      let s = Math.floor(i * scale);
      let f = i + 1 - (s + 1) / scale;
      f = f <= 0 ? 0 : f - Math.floor(f);
      if (s >= from - 1) { s = from - 1; f = 0; }
      spans.push([s, f ? [1 - f, f] : [1]]);
      continue;
    }
    const a = i * scale, b = Math.min((i + 1) * scale, from), first = Math.floor(a + 1e-9), w = [];
    for (let s = first; s < b - 1e-9; s++) w.push((Math.min(s + 1, b) - Math.max(s, a)) / (b - a));
    spans.push([first, w]);
  }
  return spans;
}

export function resizeArea(img, width, height) {
  if (img.width === width && img.height === height) return img;
  const cols = axis(img.width, width), rows = axis(img.height, height);
  const mid = new Float32Array(img.height * width * 3);
  for (let y = 0; y < img.height; y++) {
    for (let x = 0; x < width; x++) {
      const [s, w] = cols[x];
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < w.length; k++) v += w[k] * img.data[(y * img.width + s + k) * 4 + c];
        mid[(y * width + x) * 3 + c] = v;
      }
    }
  }
  const data = new Uint8ClampedArray(width * height * 4).fill(255);
  for (let y = 0; y < height; y++) {
    const [s, w] = rows[y];
    for (let x = 0; x < width; x++) {
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = 0; k < w.length; k++) v += w[k] * mid[((s + k) * width + x) * 3 + c];
        data[(y * width + x) * 4 + c] = v;
      }
    }
  }
  return { data, width, height };
}

// OpenCV's INTER_CUBIC, for images smaller than one scene crop.
export function resizeCubic(img, width, height) {
  const A = -0.75;
  const axis = (from, to) => Array.from({ length: to }, (_, i) => {
    const at = ((i + 0.5) * from) / to - 0.5, s = Math.floor(at), f = at - s;
    const far = (x) => ((A * x - 5 * A) * x + 8 * A) * x - 4 * A, near = (x) => ((A + 2) * x - (A + 3)) * x * x + 1;
    const w = [far(f + 1), near(f), near(1 - f)];
    return [[-1, 0, 1, 2].map((k) => Math.min(from - 1, Math.max(0, s + k))), [...w, 1 - w[0] - w[1] - w[2]]];
  });
  const cols = axis(img.width, width), rows = axis(img.height, height);
  const data = new Uint8ClampedArray(width * height * 4).fill(255);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) for (let c = 0; c < 3; c++) {
    let v = 0;
    for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) v += rows[y][1][j] * cols[x][1][i] * img.data[(rows[y][0][j] * img.width + cols[x][0][i]) * 4 + c];
    data[(y * width + x) * 4 + c] = v;
  }
  return { data, width, height };
}

// Square crop around a face with a margin, kept inside the image.
// Python's round() sends halves to the even neighbour.
export const round = (v) => { const f = Math.floor(v); return v - f === 0.5 ? f + (f % 2 ? 1 : 0) : Math.round(v); };
export function squareBox([x, y, w, h], W, H, margin = 1.3) {
  const cx = x + w / 2, cy = y + h / 2, side = Math.min(Math.max(w, h) * margin, W, H);
  const s = round(side);
  return [round(Math.min(Math.max(cx - side / 2, 0), W - side)), round(Math.min(Math.max(cy - side / 2, 0), H - side)), s, s];
}

// Centre and corners at native resolution: resizing erases generator traces.
export function sceneBoxes(W, H, size) {
  const cx = Math.floor((W - size) / 2), cy = Math.floor((H - size) / 2);
  return [[cx, cy], [0, 0], [W - size, 0], [0, H - size], [W - size, H - size]].map(([x, y]) => [x, y, size, size]);
}

export function toTensor(images, size) {
  const n = size * size, out = new Float32Array(images.length * 3 * n);
  images.forEach((img, b) => {
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[(b * 3 + c) * n + i] = img.data[i * 4 + c] / 255;
  });
  return out;
}
