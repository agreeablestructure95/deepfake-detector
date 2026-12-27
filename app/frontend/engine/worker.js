// Loads the models and runs every check off the main thread, on this device.
import { Analyzer } from "./analyze.js";

const LIB = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const base = new URL("../model/", import.meta.url);
const CACHE = "unmask-models-2"; // change this whenever encoder.onnx changes, or returning visitors keep the old one
let analyzer, loading;

async function fetchModel(name, onBytes) {
  const url = new URL(name, base);
  const cache = await caches?.open(CACHE).catch(() => null);
  const kept = await cache?.match(url);
  if (kept) return new Uint8Array(await kept.arrayBuffer());
  const res = await fetch(url);
  if (!res.ok) throw new Error("The models could not be downloaded. Check your connection and try again.");
  const copy = cache ? res.clone() : null;
  const save = copy ? cache.put(url, copy).catch(() => {}) : null; // private windows may refuse
  const parts = [];
  let n = 0;
  for (const reader = res.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onBytes((n += value.length));
  }
  await save;
  const all = new Uint8Array(n);
  let at = 0;
  for (const p of parts) { all.set(p, at); at += p.length; }
  return all;
}

const load = () => (loading ??= (async () => {
  const ort = await import(`${LIB}ort.wasm.min.mjs`);
  ort.env.wasm.wasmPaths = LIB;
  ort.env.logLevel = "error";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? 0 : 1;
  caches?.delete("unmask-models-1").catch(() => {});
  const [heads, norms, encoder, faces] = await Promise.all([
    fetch(new URL("heads.json", base)).then((r) => r.json()),
    fetch(new URL("norms.bin", base)).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)),
    fetchModel("encoder.onnx", (loaded) => postMessage({ download: loaded })),
    fetchModel("faces.onnx", () => {}),
  ]);
  const open = (bytes) => ort.InferenceSession.create(bytes, { executionProviders: ["wasm"] });
  analyzer = new Analyzer({ ort, heads, norms, faces: await open(faces), encoder: await open(encoder) });
})().catch((e) => { loading = null; throw e; }));

const actions = {
  load,
  image: ({ img }) => analyzer.image(img, (p) => postMessage({ step: p })),
  frame: ({ img }) => analyzer.frame(img),
  scene: async ({ img }) => (await analyzer.run("scene", analyzer.sceneCrops(img).slice(0, 1)))[0].logit,
  crop: async ({ kind, img }) => (await analyzer.run(kind, [img]))[0],
  summary: ({ kind, logits }) => analyzer.summary(kind, logits),
};

onmessage = async ({ data: { id, action, args } }) => {
  try {
    await load();
    postMessage({ id, result: (await actions[action](args)) ?? null });
  } catch (e) {
    postMessage({ id, error: e.message || String(e) });
  }
};
