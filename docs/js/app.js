import { hover, lines, matrix, modelBars, pct } from "./charts.js";

const $ = (id) => document.getElementById(id);
const NAMES = { ann: "ANN", cnn: "CNN", resnet18: "ResNet-18" };
const COLORS = { ann: "#6a4ce2", cnn: "#e8860c", resnet18: "#0b8064" };
const MAIN = "resnet18";

const loadImage = (src) => new Promise((ok, fail) => {
  const i = new Image();
  i.onload = () => ok(i);
  i.onerror = () => fail(new Error("That file could not be opened as an image."));
  i.src = src;
});
const make = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props);
  n.append(...kids);
  return n;
};
const canvas = (w, h = w) => make("canvas", { width: w, height: h });

const [site, sampleSheet, errorSheet] = await Promise.all([
  fetch("data/site.json").then((r) => r.json()),
  loadImage("data/samples.png"), loadImage("data/errors.png"),
]);
const { classes, models, samples, errors } = site;
const main = models[MAIN];
let cut = main.auto_accept.threshold;

/* ---------- inference ---------- */
const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
const waiting = new Map();
let seq = 0;
worker.onmessage = ({ data }) => {
  const { ok, fail } = waiting.get(data.id);
  waiting.delete(data.id);
  data.error ? fail(new Error(data.error)) : ok(data);
};
const ask = (model, pixels) => new Promise((ok, fail) => {
  waiting.set(++seq, { ok, fail });
  worker.postMessage({ id: seq, model, pixels });
});

function softmax(z, t) {
  const m = Math.max(...z), e = z.map((v) => Math.exp((v - m) / t)), s = e.reduce((a, b) => a + b);
  return e.map((v) => v / s);
}
function toPixels(c32) {
  const { data } = c32.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, 32, 32);
  const out = new Float32Array(3 * 1024);
  for (let i = 0; i < 1024; i++) for (let c = 0; c < 3; c++) out[c * 1024 + i] = data[i * 4 + c] / 255;
  return out;
}
async function classify(c32, model = MAIN) {
  const r = await ask(model, toPixels(c32));
  const probs = softmax(r.logits, models[model].temperature);
  const top = probs.indexOf(Math.max(...probs));
  return { ...r, probs, top, conf: probs[top] };
}
/** Halve repeatedly before the last resize: one big jump to 32 px would alias. */
function shrink(src, sx, sy, side) {
  let cur = canvas(Math.max(32, Math.min(1024, Math.round(side))));
  let g = cur.getContext("2d");
  g.fillStyle = "#fff";
  g.fillRect(0, 0, cur.width, cur.width);
  g.imageSmoothingQuality = "high";
  g.drawImage(src, sx, sy, side, side, 0, 0, cur.width, cur.width);
  while (cur.width > 32) {
    const next = canvas(Math.max(32, Math.ceil(cur.width / 2)));
    g = next.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(cur, 0, 0, next.width, next.width);
    cur = next;
  }
  return cur;
}
function tile(sheet, set, i, size = 32) {
  const c = canvas(32);
  c.getContext("2d").drawImage(sheet, (i % set.cols) * 32, Math.floor(i / set.cols) * 32, 32, 32, 0, 0, 32, 32);
  if (size !== 32) c.style.width = c.style.height = size + "px";
  return c;
}
const pick = (n, k) => {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = 0; i < k; i++) { const j = i + Math.floor(Math.random() * (n - i)); [a[i], a[j]] = [a[j], a[i]]; }
  return a.slice(0, k);
};

/* ---------- hero wall ---------- */
{
  const wall = $("wall"), g = wall.getContext("2d"), cols = 9, rows = 7, s = 80;
  const ids = pick(samples.y.length, cols * rows);
  let review = 0;
  const draw = (i, done) => {
    const k = ids[i], x = (i % cols) * s, y = Math.floor(i / cols) * s;
    g.imageSmoothingEnabled = false;
    g.drawImage(sampleSheet, (k % samples.cols) * 32, Math.floor(k / samples.cols) * 32, 32, 32, x + 4, y + 4, 72, 72);
    if (!done) { g.fillStyle = "#0b5d4bb0"; g.fillRect(x + 4, y + 4, 72, 72); return; }
    const low = samples.conf[k] < cut;
    if (low) review++;
    g.strokeStyle = low ? "#f7b52c" : "#6fe0b8";
    g.lineWidth = 5;
    g.strokeRect(x + 4.5, y + 4.5, 71, 71);
  };
  ids.forEach((_, i) => draw(i, false));
  const order = pick(ids.length, ids.length);
  const finish = () => ($("wall-note").textContent = `${ids.length - review} of ${ids.length} here needed no human.`);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { order.forEach((i) => draw(i, true)); finish(); }
  else {
    let n = 0;
    const step = () => { draw(order[n++], true); n < order.length ? setTimeout(step, 45) : finish(); };
    setTimeout(step, 400);
  }
}

/* ---------- classify one photo ---------- */
$("class-list").textContent = classes.slice(0, -1).join(", ") + " or " + classes.at(-1);
const crop = $("crop"), cg = crop.getContext("2d");
let photo = null, view = { z: 1, x: 0.5, y: 0.5 }, truth = null, runId = 0, timer;

function region() {
  const w = photo.naturalWidth ?? photo.width, h = photo.naturalHeight ?? photo.height, side = Math.min(w, h) / view.z;
  view.x = Math.min(1 - side / w / 2, Math.max(side / w / 2, view.x));
  view.y = Math.min(1 - side / h / 2, Math.max(side / h / 2, view.y));
  return { sx: view.x * w - side / 2, sy: view.y * h - side / 2, side, w, h };
}
function show() {
  const { sx, sy, side } = region();
  cg.imageSmoothingEnabled = side > 64;
  cg.fillStyle = "#fff";
  cg.fillRect(0, 0, 384, 384);
  cg.drawImage(photo, sx, sy, side, side, 0, 0, 384, 384);
  clearTimeout(timer);
  timer = setTimeout(run, 90);
}
function setPhoto(img, label = null) {
  photo = img; truth = label; view = { z: 1, x: 0.5, y: 0.5 };
  $("zoom").value = 1;
  $("zoom-row").hidden = label !== null;
  $("drop-hint").hidden = true;
  $("drop").classList.add("full");
  show();
}
function verdict(cls, label, sub, badge) {
  const v = $("verdict");
  v.className = "verdict " + cls;
  v.replaceChildren(make("div", {}, make("span", { className: "v-label", textContent: label }), make("span", { className: "v-sub", textContent: sub })));
  if (badge) v.append(make("span", { className: "v-badge", textContent: badge }));
}
function bars(probs) {
  const rows = probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 5);
  $("bars").replaceChildren(...rows.map(([p, i]) => {
    const fill = make("i");
    fill.style.width = p * 100 + "%";
    return make("div", { className: "bar" }, make("span", { textContent: classes[i] }), make("div", {}, fill), make("b", { textContent: pct(p) }));
  }));
}
function heat(c32, cam, top) {
  const h = $("heat"), g = h.getContext("2d"), n = cam.size, map = cam.data.subarray(top * n * n, (top + 1) * n * n);
  const max = Math.max(...map, 1e-6), small = canvas(n), sg = small.getContext("2d"), im = sg.createImageData(n, n);
  map.forEach((v, i) => { im.data[i * 4 + 3] = 215 * (1 - Math.max(0, v) / max); });
  sg.putImageData(im, 0, 0);
  g.clearRect(0, 0, 256, 256);
  g.imageSmoothingEnabled = false;
  g.drawImage(c32, 0, 0, 256, 256);
  g.imageSmoothingEnabled = true;
  g.imageSmoothingQuality = "high";
  g.drawImage(small, 0, 0, 256, 256);
}
async function run() {
  const id = ++runId, { sx, sy, side } = region(), c32 = side === 32 ? photo : shrink(photo, sx, sy, side);
  const sg = $("seen").getContext("2d");
  sg.drawImage(c32, 0, 0);
  try {
    const r = await classify(c32);
    if (id !== runId) return;
    const sure = r.conf >= cut;
    verdict(sure ? "" : "review", classes[r.top],
      `${pct(r.conf)} confident, ${Math.round(r.ms)} ms on this device` + (truth === null ? "" : `. True label: ${classes[truth]}`),
      sure ? "✓ Label automatically" : "? Ask a person");
    bars(r.probs);
    heat(c32, r.cam, r.top);
    const others = await Promise.all(["ann", "cnn"].map((m) => classify(c32, m)));
    if (id !== runId) return;
    $("threeup").hidden = false;
    $("threeup").replaceChildren(...[["ann", others[0]], ["cnn", others[1]], [MAIN, r]].map(([m, q]) =>
      make("div", { className: "mini" }, make("span", { textContent: `${NAMES[m]} says` }), make("b", { textContent: classes[q.top] }), make("span", { textContent: `${pct(q.conf)} confident` }))));
  } catch (e) {
    if (id === runId) verdict("review", "Could not run the model", e.message);
  }
}
async function openFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) return verdict("review", "That is not an image", "Choose a JPG, PNG or WebP photo.");
  const url = URL.createObjectURL(file);
  try { setPhoto(await loadImage(url)); } catch (e) { verdict("review", "Could not open that photo", e.message); }
  URL.revokeObjectURL(url);
}
function randomSample() {
  const i = Math.floor(Math.random() * samples.y.length);
  setPhoto(tile(sampleSheet, samples, i), samples.y[i]);
}
$("choose").onclick = () => $("file").click();
$("random").onclick = randomSample;
$("file").onchange = (e) => { openFile(e.target.files[0]); e.target.value = ""; };
const drop = $("drop");
drop.onclick = () => { if (!photo) $("file").click(); };
drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); $("file").click(); } };
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); openFile(e.dataTransfer.files[0]); };
addEventListener("paste", (e) => openFile([...e.clipboardData.files][0]));
$("zoom").oninput = (e) => { if (photo) { view.z = +e.target.value; show(); } };
let drag = null;
drop.onpointerdown = (e) => { if (photo && truth === null) { drag = { x: e.clientX, y: e.clientY, vx: view.x, vy: view.y }; drop.setPointerCapture(e.pointerId); } };
drop.onpointermove = (e) => {
  if (!drag) return;
  const { side, w, h } = region(), k = side / drop.clientWidth;
  view.x = drag.vx - ((e.clientX - drag.x) * k) / w;
  view.y = drag.vy - ((e.clientY - drag.y) * k) / h;
  show();
};
drop.onpointerup = drop.onpointercancel = () => (drag = null);

let stream = null;
$("cam").onclick = async () => {
  const v = $("video");
  if (stream) {
    const c = canvas(v.videoWidth, v.videoHeight);
    c.getContext("2d").drawImage(v, 0, 0);
    stream.getTracks().forEach((t) => t.stop());
    stream = null; v.hidden = true; $("cam").textContent = "Use camera";
    return setPhoto(c);
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    v.srcObject = stream; v.hidden = false; v.style.width = "100%"; v.style.marginTop = "14px";
    await v.play();
    $("cam").textContent = "Take photo";
  } catch { verdict("review", "No camera available", "Allow camera access in the browser, or choose a photo instead."); }
};

/* ---------- batch ---------- */
let batch = [];
const slider = $("cut");
function setCut(v) {
  cut = v; slider.value = v; $("cut-out").textContent = pct(v, 0);
}
setCut(cut);
function drawBins() {
  const review = batch.filter((b) => b.conf < cut), ok = batch.filter((b) => b.conf >= cut);
  const thumb = (b) => {
    const wrong = b.conf >= cut && b.truth !== null && b.truth !== b.top;
    b.thumb.className = "thumb" + (wrong ? " bad" : "");
    hover(b.thumb, `${b.name}\n${classes[b.top]}, ${pct(b.conf)}` + (b.truth === null ? "" : `\nTrue label: ${classes[b.truth]}`));
    return b.thumb;
  };
  const bin = (title, items, cls = "") => make("div", { className: "bin " + cls },
    make("h3", {}, title, make("span", { textContent: items.length })), make("div", { className: "thumbs" }, ...items.map(thumb)));
  $("bins").replaceChildren(bin("Ask a person", review, "review"), ...classes.map((c, i) => bin(c, ok.filter((b) => b.top === i))));
  const known = ok.filter((b) => b.truth !== null), bad = known.filter((b) => b.truth !== b.top).length;
  $("batch-status").textContent = batch.length
    ? `${ok.length} of ${batch.length} labelled automatically, ${review.length} for a person.` +
      (known.length ? ` ${bad} automatic ${bad === 1 ? "label is" : "labels are"} wrong${bad ? " (red outline)" : ""}.` : "") : "";
}
drawBins();
slider.oninput = () => { setCut(+slider.value); drawBins(); if (photo) show(); };
let batchId = 0;
async function runBatch(jobs) {
  const id = ++batchId;
  batch = [];
  $("csv").disabled = true;
  let skipped = 0;
  for (const [n, job] of jobs.entries()) {
    try {
      const { c32, thumb, name, truth } = await job();
      const r = await classify(c32);
      if (id !== batchId) return;
      batch.push({ ...r, thumb, name, truth });
    } catch { skipped++; }
    if (id !== batchId) return;
    if (n % 5 === 4 || n === jobs.length - 1) { drawBins(); $("batch-status").textContent += n < jobs.length - 1 ? ` Working on photo ${n + 2} of ${jobs.length}.` : ""; }
  }
  if (skipped) $("batch-status").textContent += ` ${skipped} could not be read.`;
  $("csv").disabled = !batch.length;
}
$("batch-sample").onclick = () => runBatch(pick(samples.y.length, 60).map((i) => async () => {
  const c32 = tile(sampleSheet, samples, i);
  return { c32, thumb: tile(sampleSheet, samples, i), name: `test photo ${samples.index[i]}`, truth: samples.y[i] };
}));
$("batch-files").onclick = () => $("batch-input").click();
$("batch-input").onchange = (e) => {
  const files = [...e.target.files].filter((f) => f.type.startsWith("image/"));
  e.target.value = "";
  if (files.length) runBatch(files.map((f) => async () => {
    const url = URL.createObjectURL(f);
    try {
      const img = await loadImage(url), side = Math.min(img.naturalWidth, img.naturalHeight);
      const sx = (img.naturalWidth - side) / 2, sy = (img.naturalHeight - side) / 2, thumb = canvas(80);
      thumb.getContext("2d").drawImage(img, sx, sy, side, side, 0, 0, 80, 80);
      return { c32: shrink(img, sx, sy, side), thumb, name: f.name, truth: null };
    } finally { URL.revokeObjectURL(url); }
  }));
};
$("csv").onclick = () => {
  // A leading = + - @ would run as a formula when the file is opened in Excel.
  const q = (s) => `"${String(s).replace(/^[=+\-@]/, "'$&").replaceAll('"', '""')}"`;
  const text = ["file,label,confidence,decision", ...batch.map((b) =>
    [q(b.name), classes[b.top], b.conf.toFixed(4), b.conf >= cut ? "automatic" : "review"].join(","))].join("\r\n");
  const a = make("a", { href: URL.createObjectURL(new Blob([text], { type: "text/csv" })), download: "snapsort-labels.csv" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

/* ---------- game ---------- */
function startGame() {
  const ids = pick(samples.y.length, 10), area = $("game-area");
  let n = 0, you = 0, ai = 0;
  const round = () => {
    const i = ids[n], big = tile(sampleSheet, samples, i), msg = make("p", { className: "score", textContent: `Photo ${n + 1} of 10. You ${you}, model ${ai}` });
    big.className = "big";
    const btns = classes.map((c, k) => make("button", { className: "btn", textContent: c, onclick: () => answer(k) }));
    const next = make("button", { className: "btn primary", textContent: n < 9 ? "Next photo" : "See the score", hidden: true, onclick: () => (++n < 10 ? round() : end()) });
    const answer = (k) => {
      const t = samples.y[i], m = samples.pred[i];
      you += k === t; ai += m === t;
      btns.forEach((b, j) => { b.disabled = true; if (j === t) b.classList.add("right"); else if (j === k) b.classList.add("wrong"); });
      msg.textContent = `${k === t ? "Correct" : `It was ${classes[t]}`}. The model said ${classes[m]}. You ${you}, model ${ai}`;
      next.hidden = false; next.focus();
    };
    area.replaceChildren(big, msg, make("div", { className: "choices" }, ...btns), next);
  };
  const end = () => area.replaceChildren(
    make("p", { className: "save", textContent: you > ai ? "You win" : you === ai ? "A draw" : "The model wins" }),
    make("p", { className: "score", textContent: `You ${you} of 10, model ${ai} of 10` }),
    make("button", { className: "btn primary", textContent: "Play again", onclick: startGame }));
  round();
}
$("game-start").onclick = startGame;

/* ---------- results ---------- */
$("results-lead").textContent = `Accuracy is measured on the 10,000 CIFAR-10 test photos, after training ended. Only the training chart uses validation photos. The compressed ResNet-18 running in this page scores ${pct(main.web_acc, 2)}; the original scores ${pct(main.test_acc, 2)}.`;
const order = ["ann", "cnn", MAIN];
modelBars($("c-models"), order.map((m) => ({ name: NAMES[m], value: models[m].test_acc, color: COLORS[m],
  tip: `${NAMES[m]}: ${pct(models[m].test_acc, 2)}\n95% interval ${pct(models[m].ci[0])} to ${pct(models[m].ci[1])}\n${models[m].params.toLocaleString("en-IN")} parameters` })));
$("c-models").append(make("div", { className: "scroll" }, make("table", {},
  make("thead", {}, make("tr", {}, ...["Model", "Parameters", "Download", "Best epoch"].map((t) => make("th", { scope: "col", textContent: t })))),
  make("tbody", {}, ...order.map((m) => make("tr", {}, ...[NAMES[m], models[m].params.toLocaleString("en-IN"), models[m].mb.toFixed(1) + " MB",
    `${models[m].best_epoch} of ${models[m].history.length}`].map((t) => make("td", { textContent: t }))))))));
lines($("c-curves"), {
  series: order.map((m) => ({ name: NAMES[m], color: COLORS[m], points: models[m].history.map((h) => [h.epoch, h.val_acc]) })),
  yMin: 0.3, yMax: 1, yTicks: [0.4, 0.6, 0.8, 1], yFmt: (v) => pct(v, 0), xLabel: "Epoch", xTicks: [1, 5, 10, 15, 20], label: "Validation accuracy by epoch",
  tipFmt: (x, rows) => `Epoch ${x}\n` + rows.map((r) => `${r.name} ${pct(r.p[1])}`).join("\n"),
});
function showMatrix(m) {
  [...$("cm-models").children].forEach((b) => b.setAttribute("aria-pressed", b.dataset.m === m));
  const cm = models[m].confusion, d = $("cm-detail");
  let worst = [0, 1, 0];
  cm.forEach((row, r) => row.forEach((v, k) => { if (r !== k && v > worst[2]) worst = [r, k, v]; }));
  const note = (r, k, v) => {
    const kids = [make("p", {}, make("b", { textContent: r === k ? `${v} of 1,000 ${classes[r]} photos were right.` : `${v} of 1,000 ${classes[r]} photos were labelled ${classes[k]}.` }))];
    if (r !== k && v && m === MAIN) {
      const ids = errors.y.map((_, i) => i).filter((i) => errors.y[i] === r && errors.pred[i] === k);
      const thumbs = ids.slice(0, 24).map((i) => { const c = tile(errorSheet, errors, i); c.className = "thumb"; hover(c, `Labelled ${classes[k]}, ${pct(errors.conf[i])} confident`); return c; });
      kids.push(make("div", { className: "thumbs" }, ...thumbs));
      if (ids.length > 24) kids.push(make("p", { textContent: `Showing 24 of ${ids.length}.` }));
    }
    d.replaceChildren(...kids);
  };
  matrix($("c-cm"), cm, classes, note);
  note(...worst);
  d.prepend(make("p", { textContent: "Pick any square to see the photos behind it. This is the most common mistake:" }));
}
$("cm-models").append(...order.map((m) => { const b = make("button", { textContent: NAMES[m], onclick: () => showMatrix(m) }); b.dataset.m = m; return b; }));
showMatrix(MAIN);
$("t-class").append(
  make("thead", {}, make("tr", {}, ...["Class", "Precision", "Recall", "F1 score"].map((t) => make("th", { scope: "col", textContent: t })))),
  make("tbody", {}, ...classes.map((c) => make("tr", {}, make("td", { textContent: c }),
    ...["precision", "recall", "f1-score"].map((k) => make("td", { textContent: pct(main.per_class[c][k]) }))))));

/* ---------- business case ---------- */
const rupees = (v) => (v < 0 ? "−" : "") + "₹" + Math.abs(Math.round(v)).toLocaleString("en-IN");
function business() {
  const f = Object.fromEntries([...new FormData($("biz-form"))].map(([k, v]) => [k, Math.max(0, +v || 0)]));
  const human = Math.min(100, f.human) / 100, perPhoto = (f.sec / 3600) * f.wage + (1 - human) * f.err;
  const manual = f.n * perPhoto;
  const cost = (r) => f.run + f.n * (r.coverage * (1 - (r.accuracy ?? 1)) * f.err + (1 - r.coverage) * perPhoto);
  const curve = main.threshold_curve.map((r) => ({ ...r, cost: cost(r) }));
  const at = curve.reduce((a, b) => (Math.abs(b.threshold - main.auto_accept.threshold) < Math.abs(a.threshold - main.auto_accept.threshold) ? b : a));
  const saved = manual - at.cost, hours = (f.n * at.coverage * f.sec) / 3600;
  $("biz-out").replaceChildren(
    make("p", { textContent: saved >= 0 ? "Saved each month" : "Extra cost each month" }),
    make("p", { className: "save" + (saved < 0 ? " neg" : ""), textContent: rupees(Math.abs(saved)) }),
    make("p", { textContent: `At a ${pct(at.threshold, 0)} cut-off, the model labels ${pct(at.coverage)} of photos and gets ${pct(at.accuracy)} of those right. That frees about ${Math.round(hours).toLocaleString("en-IN")} staff hours.` }),
    make("div", { className: "scroll" }, make("table", {}, make("tbody", {},
      ...[["All by hand", manual], ["With SnapSort", at.cost]].map(([a, b]) => make("tr", {}, make("td", { textContent: a }), make("td", { textContent: rupees(b) + " a month" })))))));
  const top = Math.max(manual, ...curve.map((r) => r.cost)) * 1.12 || 1, mag = 10 ** Math.floor(Math.log10(top)), stepv = [0.2, 0.25, 0.5, 1, 2].map((k) => k * mag).find((k) => top / k <= 5) ?? mag * 2;
  const ticks = []; for (let v = 0; v <= top; v += stepv) ticks.push(v);
  lines($("c-cost"), {
    series: [{ name: "With SnapSort", color: COLORS[MAIN], points: curve.map((r) => [r.threshold, r.cost]), mark: [at.threshold, at.cost], markText: `Chosen cut-off, ${pct(at.threshold, 0)}` }],
    w: innerWidth < 700 ? 560 : 1160, h: 330, yMin: 0, yMax: top, yTicks: ticks, yFmt: (v) => "₹" + new Intl.NumberFormat("en-IN", { notation: "compact" }).format(v),
    xLabel: "Confidence cut-off", xTicks: [0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => ({ v: Math.min(v, 0.999), t: pct(v, 0) })), label: "Monthly cost by confidence cut-off",
    ref: { y: manual, text: `All by hand ${rupees(manual)}` },
    tipFmt: (x) => { const r = curve.find((q) => q.threshold === x); return `Cut-off ${pct(x, x > 0.99 ? 1 : 0)}\n${rupees(r.cost)} a month\n${pct(r.coverage)} automatic, ${r.accuracy === null ? "none accepted" : pct(r.accuracy) + " right"}`; },
  });
}
$("biz-form").oninput = business;
$("biz-form").onsubmit = (e) => e.preventDefault();
business();

/* ---------- method ---------- */
$("steps").append(...[
  ["Collect", "60,000 labelled CIFAR-10 photos, 6,000 per class."],
  ["Preprocess", "Scale pixels, normalise colours, flip and shift training photos at random."],
  ["Split", "45,000 to learn, 5,000 to validate, 10,000 to test."],
  ["Choose models", "The course ANN, a deeper CNN and a pretrained ResNet-18."],
  ["Train", "8 to 15 passes over the training photos, on an ordinary laptop."],
  ["Validate", "Keep the epoch, the confidence scaling and the cut-off that work best on validation photos."],
  ["Test", "Score each model once on photos it has never met."],
  ["Predict", "Export to ONNX and run in the browser."],
].map(([t, d]) => make("li", {}, make("b", { textContent: t }), d)));

/* ---------- warm up ---------- */
ask(MAIN).then(() => {
  if (!photo) verdict("idle", "Ready", "Choose a photo, or try a random test photo.");
}).catch((e) => verdict("review", "The model did not load", e.message));
document.body.dataset.ready = "1";
