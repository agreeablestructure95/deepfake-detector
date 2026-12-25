// node --test tests/js/*.test.mjs   (golden values come from OpenCV and Python)
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { Analyzer } from "../../app/frontend/engine/analyze.js";
import { decode } from "../../app/frontend/engine/faces.js";
import { crop, resizeArea, resizeCubic, sceneBoxes, squareBox } from "../../app/frontend/engine/pixels.js";

const g = JSON.parse(readFileSync(new URL("golden.json", import.meta.url)));
const img = { width: g.width, height: g.height, data: new Uint8ClampedArray(g.width * g.height * 4).fill(255) };
g.rgb.forEach((v, i) => { img.data[Math.floor(i / 3) * 4 + (i % 3)] = v; });

for (const c of g.resize) {
  test(`${c.kind} resize to ${c.w}x${c.h} matches OpenCV`, () => {
    const out = (c.kind === "area" ? resizeArea : resizeCubic)(img, c.w, c.h);
    const worst = Math.max(...c.out.map((v, i) => Math.abs(v - out.data[Math.floor(i / 3) * 4 + (i % 3)])));
    assert.ok(worst <= 1, `off by ${worst}`);
  });
}

test("face crops match Python", () => {
  for (const b of g.square) assert.deepEqual(squareBox(b.in, b.W, b.H), b.out);
});

test("scene crops stay inside the image at native size", () => {
  for (const [x, y, w, h] of sceneBoxes(301, 224, 224)) assert.ok(x >= 0 && y >= 0 && x + w <= 301 && y + h <= 224);
  assert.equal(crop(img, 3, 2, 10, 5).data[0], img.data[(2 * 57 + 3) * 4]);
});

test("overlapping face detections are merged", () => {
  const out = Object.fromEntries([8, 16, 32].flatMap((s) => {
    const n = (640 / s) ** 2;
    return [[`cls_${s}`, new Float32Array(n)], [`obj_${s}`, new Float32Array(n)], [`bbox_${s}`, new Float32Array(n * 4)]];
  }));
  for (const [i, score] of [[210, 0.9], [211, 0.95], [390, 0.8], [5, 0.3]]) {
    out.cls_32[i] = out.obj_32[i] = score;
    out.bbox_32.set([0.5, 0.5, Math.log(4), Math.log(4)], i * 4);
  }
  assert.deepEqual(decode(out).map((f) => Math.round(f.score * 100)), [95, 80]);
});

test("a video is judged on its mean logit", () => {
  const a = new Analyzer({ heads: { size: 224, face: { temperature: 1 } } });
  assert.equal(a.summary("face", [-3, -3, 5]).verdict, "inconclusive");
  assert.equal(a.summary("face", [2, 2, 2]).verdict, "likely_manipulated");
});
