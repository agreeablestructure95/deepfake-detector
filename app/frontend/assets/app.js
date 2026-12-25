const $ = (id) => document.getElementById(id);
const LOW = 0.35, HIGH = 0.65;

const SAMPLES = [
  { src: "assets/samples/real.jpg", name: "harbour.jpg", label: "Real photo" },
  { src: "assets/samples/generated.jpg", name: "doormat.jpg", label: "Stable Diffusion 1.5" },
];

const state = { result: null, image: null, file: null };

// ----- helpers ---------------------------------------------------------
// shown between 1% and 99%: a calibrated score is never certainty
const pct = (p) => `${Math.min(99, Math.max(1, Math.round(p * 100)))}%`;
const band = (p) => (p >= HIGH ? "fake" : p <= LOW ? "auth" : "unsure");
const VERDICT = { fake: "Likely manipulated", unsure: "Inconclusive", auth: "Likely authentic" };
const READING = { fake: "Manipulated", unsure: "Unclear", auth: "Authentic" };

function el(tag, attrs = {}, text) {
  const n = document.createElement(tag);
  Object.entries(attrs).forEach(([k, v]) => (k === "class" ? (n.className = v) : n.setAttribute(k, v)));
  if (text !== undefined) n.textContent = text;
  return n;
}

function formatBytes(b) {
  return b > 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MB` : `${Math.round(b / 1024)} KB`;
}

// Where on the face the heatmap is strongest, in words people can check.
function hotspot(grid) {
  const n = grid.length;
  let best = -1, by = 0;
  grid.forEach((row, y) => row.forEach((v) => { if (v > best) { best = v; by = y; } }));
  const third = by / n;
  if (third < 0.34) return "the upper part of the face, around the eyes and forehead";
  if (third < 0.67) return "the middle of the face";
  return "the lower part of the face, around the mouth and jaw";
}

// ----- drawing ---------------------------------------------------------
function heatCanvas(grid) {
  const n = grid.length;
  const c = el("canvas");
  c.width = c.height = n;
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(n, n);
  grid.forEach((row, y) => row.forEach((v, x) => {
    const i = (y * n + x) * 4;
    img.data[i] = 179; img.data[i + 1] = 38; img.data[i + 2] = 30;
    img.data[i + 3] = Math.round(Math.pow(v, 1.4) * 170);
  }));
  ctx.putImageData(img, 0, 0);
  return c;
}

function draw() {
  const { result, image } = state;
  if (!image) return;
  const canvas = $("canvas");
  const maxW = canvas.parentElement.clientWidth - 56;
  // small images (video face crops) are enlarged so the evidence map is legible
  const scale = Math.min(4, maxW / image.width, 600 / image.height);
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(image.width * scale * ratio);
  canvas.height = Math.round(image.height * scale * ratio);
  canvas.style.width = `${Math.round(image.width * scale)}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio * scale, 0, 0, ratio * scale, 0, 0);
  ctx.drawImage(image, 0, 0);
  if (!result || result.status !== "ok") return;

  // boxes are reported in the coordinates of the image as analysed
  const src = result.kind === "video" ? result.keyframe?.size : result.size;
  const k = src ? image.width / src[0] : 1;
  const faces = result.kind === "video" ? (result.keyframe ? [result.keyframe] : []) : result.faces;
  const showHeat = $("heat").checked;
  faces.forEach((f, i) => {
    const [x, y, w, h] = f.box.map((v) => v * k);
    if (showHeat && f.heatmap) {
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(heatCanvas(f.heatmap), x, y, w, h);
    }
    const b = band(f.p_fake);
    const color = b === "fake" ? "#b3261e" : b === "unsure" ? "#94670f" : "#16202a";
    ctx.lineWidth = 3 / scale;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, w, h);
    const label = `${result.kind === "video" ? "Strongest frame" : `Face ${i + 1}`}: ${pct(f.p_fake)}`;
    ctx.font = `650 ${14 / scale}px "Schibsted Grotesk", sans-serif`;
    const tw = ctx.measureText(label).width + 12 / scale;
    // above the box if there is room, otherwise just inside its top edge
    const ly = y > 24 / scale ? y - 22 / scale : y + 1.5 / scale;
    ctx.fillStyle = color;
    ctx.fillRect(x - 1.5 / scale, ly, tw, 22 / scale);
    ctx.fillStyle = "#fff";
    ctx.fillText(label, x + 5 / scale, ly + 16 / scale);
  });
}

// ----- report ----------------------------------------------------------
function findings(r) {
  const out = [];
  if (r.kind === "image") {
    const n = r.faces.length;
    if (n === 0) out.push("No face was found, so only the whole-image check applies.");
    r.faces.forEach((f, i) => {
      const lead = n === 1 ? "One face was found. The face model rates it" : `${i === 0 ? `${n} faces were found. ` : ""}Face ${i + 1} is rated`;
      const where = f.p_fake >= LOW ? ` The evidence is strongest in ${hotspot(f.heatmap)}.` : "";
      out.push(`${lead} ${pct(f.p_fake)} likely to be manipulated.${where}`);
    });
    if (r.scene) out.push(`The whole-image model rates the photo ${pct(r.scene.p_fake)} likely to be AI-generated, averaged over ${r.scene.crops} crops at full resolution.`);
  } else {
    out.push(`${r.frames_analyzed} frames were sampled from ${r.duration_s.toFixed(1)} seconds of video. Faces were found in ${r.frames_with_faces} of them.`);
    if (r.keyframe) {
      out.push(`Averaged across those frames, the face model rates the video ${pct(r.p_fake)} likely to be manipulated. The most suspicious frame, at ${r.keyframe.t.toFixed(1)} s, is shown with its evidence map; there the score is ${pct(r.keyframe.p_fake)}.`);
    } else if (r.deciding_signal === "scene") {
      out.push(`With no faces to examine, the whole-image model was run on the frames instead and rates them ${pct(r.p_fake)} likely to be AI-generated.`);
    }
  }
  return out;
}

function signalRows(r) {
  const rows = [];
  if (r.kind === "image") {
    r.faces.forEach((f, i) => rows.push([`Face ${i + 1}`, f.p_fake]));
    if (r.scene) rows.push(["Whole image", r.scene.p_fake]);
  } else {
    if (r.keyframe) {
      rows.push(["Face, video average", r.p_fake]);
      rows.push([`Face at ${r.keyframe.t.toFixed(1)} s`, r.keyframe.p_fake]);
    } else if (r.deciding_signal === "scene") rows.push(["Whole frames", r.p_fake]);
  }
  return rows;
}

function showReport(r, file) {
  $("report-error").hidden = true;
  $("f-time").textContent = `${(r.elapsed_ms / 1000).toFixed(1)} s`;
  if (r.status !== "ok") {
    $("report").hidden = true;
    $("report-empty").hidden = false;
    $("report-empty").innerHTML = "";
    $("report-empty").append(el("p", {}, r.message + " Try a photo with a clearly visible face, or a different file."));
    return;
  }
  const b = band(r.p_fake);
  $("report-empty").hidden = true;
  $("report").hidden = false;
  const v = $("verdict");
  v.textContent = VERDICT[b];
  v.className = `verdict ${b}`;
  $("needle").style.left = `${r.p_fake * 100}%`;
  $("meter").setAttribute("aria-label", `Probability of manipulation ${pct(r.p_fake)}`);
  const what = r.deciding_signal === "scene" ? "AI generation" : "a manipulated face";
  $("meter-caption").innerHTML = "";
  $("meter-caption").append("Probability of ", what, ": ", el("b", {}, pct(r.p_fake)));

  const fd = $("findings");
  fd.innerHTML = "";
  findings(r).forEach((t) => fd.append(el("p", {}, t)));

  const tb = $("signals");
  tb.innerHTML = "";
  signalRows(r).forEach(([name, p]) => {
    const tr = el("tr");
    tr.append(el("td", {}, name), el("td", { class: "num" }, pct(p)), el("td", { class: `r-${band(p)}` }, READING[band(p)]));
    tb.append(tr);
  });

  $("tools").hidden = !((r.kind === "image" && r.faces.length) || r.keyframe);
  renderTimeline(r);
}

function renderTimeline(r) {
  const fig = $("timeline");
  if (r.kind !== "video") { fig.hidden = true; return; }
  fig.hidden = false;
  const plot = $("tl-plot");
  plot.innerHTML = "";
  r.timeline.forEach((f) => {
    const bar = el("span", { class: "tl-bar", title: f.p_fake == null ? `${f.t} s: no face` : `${f.t} s: ${pct(f.p_fake)}` });
    if (f.p_fake == null) bar.classList.add("none");
    else { bar.classList.add(band(f.p_fake)); bar.style.height = `${Math.max(4, f.p_fake * 100)}%`; }
    plot.append(bar);
  });
  const axis = $("tl-axis");
  axis.innerHTML = "";
  axis.append(el("span", {}, "0 s"), el("span", {}, `${r.duration_s.toFixed(1)} s`));
}

function showError(msg) {
  $("report").hidden = true;
  $("report-empty").hidden = true;
  const box = $("report-error");
  box.hidden = false;
  box.innerHTML = "";
  box.append(el("p", {}, msg));
  const again = el("button", { class: "button button-quiet", type: "button" }, "Choose another file");
  again.addEventListener("click", reset);
  box.append(again);
}

// ----- flow ------------------------------------------------------------
function reset() {
  current++;
  $("scan").hidden = true;
  Object.assign(state, { result: null, image: null, file: null });
  $("canvas").hidden = true;
  $("drop").hidden = false;
  $("tools").hidden = true;
  $("timeline").hidden = true;
  $("report").hidden = true;
  $("report-error").hidden = true;
  $("report-empty").hidden = false;
  $("report-empty").innerHTML = "";
  $("report-empty").append(el("p", {}, "Load a file to start. The report lists every signal the detectors found, how strong each one is, and where on the image it came from."));
  ["f-name", "f-type", "f-time"].forEach((id) => ($(id).textContent = id === "f-name" ? "None yet" : "None"));
  $("exhibit").textContent = "No file loaded";
  $("file").value = "";
}

function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

// ----- engine (runs in a worker on this device) -------------------------
const FRAMES = 12; // per video
const DOWNLOAD = 100785193; // encoder.onnx, for the progress figure
const worker = new Worker(new URL("../engine/worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let calls = 0, onStep = () => {};
worker.onmessage = ({ data }) => {
  if (data.download) { status(`Getting the models, ${Math.min(100, Math.round((data.download / DOWNLOAD) * 100))}%`); return; }
  if (data.step) { onStep(data.step); return; }
  const { resolve, reject } = waiting.get(data.id);
  waiting.delete(data.id);
  if (data.error) reject(new Error(data.error)); else resolve(data.result);
};
worker.onerror = () => {
  waiting.forEach(({ reject }) => reject(new Error("This browser could not start the models. Try a current version of Chrome, Edge, Firefox or Safari.")));
  waiting.clear();
};
function engine(action, args = {}) {
  return new Promise((resolve, reject) => {
    waiting.set(++calls, { resolve, reject });
    worker.postMessage({ id: calls, action, args }, args.img ? [args.img.data.buffer] : []);
  });
}
const status = (text) => { $("f-time").textContent = text; };

// Pixels at native size, within the limits the models were tested with.
function pixels(source, w, h) {
  const k = Math.min(1, 2400 / Math.max(w, h));
  const c = el("canvas");
  c.width = Math.max(1, Math.round(w * k));
  c.height = Math.max(1, Math.round(h * k));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.fillStyle = "#fff"; // transparent areas
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(source, 0, 0, c.width, c.height);
  const { data, width, height } = ctx.getImageData(0, 0, c.width, c.height);
  return { canvas: c, img: { data, width, height } };
}

const once = (target, ok) => new Promise((resolve, reject) => {
  target.addEventListener(ok, resolve, { once: true });
  target.addEventListener("error", () => reject(new Error("This browser cannot play that video. MP4 with H.264 works almost everywhere.")), { once: true });
});

async function examineVideo(url) {
  const t0 = performance.now();
  const video = el("video", { playsinline: "", preload: "auto" });
  video.muted = true;
  const ready = once(video, "loadeddata");
  video.src = url;
  await ready;
  let duration = video.duration;
  if (!Number.isFinite(duration)) { // recordings without a length in the header
    const found = once(video, "durationchange");
    video.currentTime = 1e7;
    await found;
    duration = video.duration;
  }
  const n = Math.min(FRAMES, Math.max(1, Math.floor(duration * 15)));
  const timeline = [], logits = [], spare = [];
  let worst = null;
  for (let i = 0; i < n; i++) {
    const t = Math.min(duration - 0.05, (duration * i) / Math.max(1, n - 1));
    const seeked = once(video, "seeked");
    video.currentTime = Math.max(0, t) + 0.001;
    await seeked;
    const { canvas, img } = pixels(video, video.videoWidth, video.videoHeight);
    const size = [img.width, img.height];
    if (i % Math.ceil(n / 4) === 0) spare.push(canvas);
    const faces = await engine("frame", { img });
    faces.forEach((f) => {
      logits.push(f.logit);
      if (!worst || f.p_fake > worst.p_fake) worst = { t: Math.max(0, t), canvas, size, box: f.box, p_fake: f.p_fake, heatmap: f.heatmap };
    });
    timeline.push({ t: Math.round(Math.max(0, t) * 100) / 100, faces: faces.length, p_fake: faces.length ? Math.max(...faces.map((f) => f.p_fake)) : null });
    status(`Frame ${i + 1} of ${n}`);
  }
  const base = { kind: "video", status: "ok", duration_s: duration, frames_analyzed: n, frames_with_faces: timeline.filter((f) => f.faces).length, timeline };
  if (logits.length) {
    Object.assign(base, await engine("summary", { kind: "face", logits }), { deciding_signal: "face", keyframe: worst });
  } else {
    const scenes = [];
    for (const [i, c] of spare.entries()) {
      status(`No faces. Checking whole frames, ${i + 1} of ${spare.length}`);
      const { data, width, height } = c.getContext("2d").getImageData(0, 0, c.width, c.height);
      scenes.push(await engine("scene", { img: { data, width, height } }));
    }
    Object.assign(base, await engine("summary", { kind: "scene", logits: scenes }), { deciding_signal: "scene" });
  }
  return { ...base, elapsed_ms: performance.now() - t0 };
}

let current = 0;
async function examine(file) {
  const run = ++current; // a newer file replaces this one
  const isVideo = file.type.startsWith("video/") || /\.(mp4|mov|webm|mkv)$/i.test(file.name);
  if (!isVideo && !file.type.startsWith("image/")) { showError("Choose a JPEG, PNG or WebP photo, or an MP4, MOV or WebM video."); return; }
  state.file = file;
  state.result = null;
  $("f-name").textContent = file.name;
  $("f-type").textContent = `${isVideo ? "Video" : "Photo"}, ${formatBytes(file.size)}`;
  status("Starting");
  $("exhibit").textContent = `Exhibit: ${file.name}`;
  $("drop").hidden = true;
  $("report").hidden = true;
  $("report-error").hidden = true;
  $("scan").hidden = false;

  const url = URL.createObjectURL(file);
  try {
    let r;
    if (isVideo) {
      await engine("load");
      r = await examineVideo(url);
    } else {
      state.image = await loadImage(url).catch(() => { throw new Error("That file could not be read as an image."); });
      $("canvas").hidden = false;
      draw();
      await engine("load");
      status("Examining");
      onStep = (p) => status(`Examining, ${Math.round(p * 100)}%`);
      r = await engine("image", { img: pixels(state.image, state.image.naturalWidth, state.image.naturalHeight).img });
    }
    if (run !== current) return;
    state.result = r;
    if (r.keyframe) {
      state.image = r.keyframe.canvas;
      $("canvas").hidden = false;
    } else if (isVideo) $("drop").hidden = false;
    draw();
    showReport(r, file);
  } catch (e) {
    if (run !== current) return;
    status("Not examined");
    showError(e.message);
    if (!state.image) $("drop").hidden = false;
  } finally {
    if (run === current) $("scan").hidden = true;
    URL.revokeObjectURL(url);
  }
}

function downloadReport() {
  if (!state.result) return;
  const data = { ...state.result, file: state.file?.name, examined_at: new Date().toISOString() };
  if (data.keyframe) data.keyframe = { ...data.keyframe, canvas: undefined };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const a = el("a", { href: URL.createObjectURL(blob), download: `unmask-report-${(state.file?.name || "file").replace(/\.[^.]+$/, "")}.json` });
  a.click();
}

// ----- results section -------------------------------------------------
const GEN_NAMES = { SD14: "Stable Diffusion 1.4", SD15: "Stable Diffusion 1.5", ADM: "ADM (guided diffusion)" };

function aucRow(name, s, held) {
  const tr = el("tr");
  const bar = el("div", { class: `auc-bar${held ? " held" : ""}` });
  const i = el("i");
  i.style.width = `${Math.max(0, (s.auc - 0.5) / 0.5) * 100}%`;
  bar.append(i);
  const td = el("td");
  td.append(bar);
  tr.append(el("td", {}, name), el("td", { class: "num" }, s.auc.toFixed(3)), td);
  return tr;
}

function table(head) {
  const t = el("table");
  const tr = el("tr");
  head.forEach((h) => tr.append(el("th", { scope: "col" }, h)));
  const thead = el("thead");
  thead.append(tr);
  t.append(thead, el("tbody"));
  return t;
}

async function loadResults() {
  const get = (f) => fetch(`model/${f}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const card = { face: await get("face_results"), scene: await get("scene_results") };
  const face = $("res-face"), scene = $("res-scene");
  face.innerHTML = scene.innerHTML = "";
  if (card.face) {
    const t = table(["Level", "AUC", "0.5 to 1.0"]);
    t.tBodies[0].append(aucRow("Per video", card.face.video_level), aucRow("Per frame", card.face.frame_level));
    face.append(t, el("p", { class: "res-note" },
      `${card.face.test_videos} test videos never used in training, three frames averaged per video. Accuracy per video: ${pct(card.face.video_level.accuracy)}.`));
  } else face.append(el("p", { class: "muted" }, "No results published yet."));
  if (card.scene) {
    const t = table(["Generator", "AUC", "0.5 to 1.0"]);
    Object.entries(card.scene.per_generator).forEach(([g, s]) =>
      t.tBodies[0].append(aucRow(s.held_out ? `${GEN_NAMES[g] || g}, not seen in training` : GEN_NAMES[g] || g, s, s.held_out)));
    scene.append(t, el("p", { class: "res-note" },
      `Each row compares one generator's images with real photos, all saved as JPEG so file format gives nothing away. Ochre rows are generators left out of training entirely, the honest test of generalisation. Overall AUC: ${card.scene.validation.auc.toFixed(3)}.`));
  } else scene.append(el("p", { class: "muted" }, "No results published yet."));
}

// ----- wiring ----------------------------------------------------------
async function init() {
  $("file").addEventListener("change", (e) => e.target.files[0] && examine(e.target.files[0]));
  $("again").addEventListener("click", reset);
  $("download").addEventListener("click", downloadReport);
  $("heat").addEventListener("change", draw);
  window.addEventListener("resize", () => requestAnimationFrame(draw));

  const stage = $("stage");
  ["dragenter", "dragover"].forEach((t) => stage.addEventListener(t, (e) => { e.preventDefault(); stage.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((t) => stage.addEventListener(t, (e) => { e.preventDefault(); stage.classList.remove("dragging"); }));
  stage.addEventListener("drop", (e) => e.dataTransfer.files[0] && examine(e.dataTransfer.files[0]));

  const row = document.querySelector(".sample-row");
  const available = await Promise.all(SAMPLES.map((s) => fetch(s.src, { method: "HEAD" }).then((r) => r.ok).catch(() => false)));
  SAMPLES.forEach((s, i) => {
    if (!available[i]) return;
    const b = el("button", { class: "sample", type: "button" });
    b.append(el("img", { src: s.src, alt: "" }), el("span", {}, s.label));
    b.addEventListener("click", async () => {
      const blob = await (await fetch(s.src)).blob();
      examine(new File([blob], s.name, { type: "image/jpeg" }));
    });
    row.append(b);
  });
  $("samples").hidden = !available.some(Boolean);

  loadResults();
}

init();
