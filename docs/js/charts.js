const NS = "http://www.w3.org/2000/svg";
const tip = document.getElementById("tip");
export const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";

export function el(tag, attrs = {}, parent, text) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text != null) n.textContent = text;
  parent?.append(n);
  return n;
}
function svg(host, w, h, label) {
  host.replaceChildren();
  return el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label }, host);
}
export function hover(node, text) {
  node.addEventListener("pointermove", (e) => {
    tip.textContent = typeof text === "function" ? text(e) : text;
    tip.hidden = false;
    const { width, height } = tip.getBoundingClientRect();
    tip.style.left = Math.max(8, Math.min(e.clientX + 14, innerWidth - width - 8)) + "px";
    tip.style.top = (e.clientY + 18 + height > innerHeight ? e.clientY - height - 12 : e.clientY + 18) + "px";
  });
  node.addEventListener("pointerleave", () => (tip.hidden = true));
}
const barPath = (x, y, w, h, r = 4) =>
  `M${x} ${y}h${Math.max(0, w - r)}q${r} 0 ${r} ${r}v${h - 2 * r}q0 ${r} ${-r} ${r}h${-Math.max(0, w - r)}z`;

export function modelBars(host, rows) {
  const s = svg(host, 560, rows.length * 62 + 12, rows.map((r) => `${r.name} ${pct(r.value)}`).join(", "));
  rows.forEach((r, i) => {
    const y = i * 62 + 6, w = 440 * r.value;
    el("text", { x: 0, y: y + 13, class: "val", style: "font-size:14px" }, s, r.name);
    const p = el("path", { d: barPath(0, y + 21, w, 22), fill: r.color }, s);
    el("text", { x: w + 10, y: y + 38, class: "val", style: "font-size:17px" }, s, pct(r.value));
    hover(p, r.tip);
  });
}

export function lines(host, { series, yMin, yMax, yTicks, yFmt, xLabel, xTicks, label, ref, w = 560, h = 300, tipFmt }) {
  host.replaceChildren();
  if (series.length > 1) {
    const lg = document.createElement("div");
    lg.className = "legend";
    for (const x of series) {
      const sp = document.createElement("span"), i = document.createElement("i");
      i.style.background = x.color;
      sp.append(i, x.name);
      lg.append(sp);
    }
    host.append(lg);
  }
  const box = document.createElement("div");
  host.append(box);
  const s = svg(box, w, h, label), L = 62, R = 16, T = 22, B = 44;
  const xs = series.flatMap((x) => x.points.map((p) => p[0]));
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const X = (v) => L + ((v - x0) / (x1 - x0 || 1)) * (w - L - R);
  const Y = (v) => T + (1 - (v - yMin) / (yMax - yMin)) * (h - T - B);
  for (const t of yTicks) {
    el("line", { x1: L, x2: w - R, y1: Y(t), y2: Y(t), stroke: "#d9e1dc" }, s);
    el("text", { x: L - 9, y: Y(t) + 4, "text-anchor": "end" }, s, yFmt(t));
  }
  for (const t of xTicks) if ((t.v ?? t) <= x1) el("text", { x: X(t.v ?? t), y: h - 22, "text-anchor": "middle" }, s, t.t ?? t);
  el("text", { x: (L + w - R) / 2, y: h - 3, "text-anchor": "middle" }, s, xLabel);
  if (ref) {
    el("line", { x1: L, x2: w - R, y1: Y(ref.y), y2: Y(ref.y), stroke: "#55665f", "stroke-width": 1.5, "stroke-dasharray": "6 4" }, s);
    el("text", { x: L + 6, y: Y(ref.y) - 7, class: "val" }, s, ref.text);
  }
  for (const x of series) {
    el("path", { d: "M" + x.points.map((p) => `${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join("L"), fill: "none", stroke: x.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, s);
    const e = x.mark ?? x.points.at(-1);
    el("circle", { cx: X(e[0]), cy: Y(e[1]), r: 5, fill: x.color, stroke: "#fff", "stroke-width": 2 }, s);
    if (x.mark) el("text", { x: Math.min(Math.max(X(e[0]), L + 60), w - R - 60), y: Y(e[1]) + 24, "text-anchor": "middle", class: "val" }, s, x.markText);
  }
  const cross = el("line", { y1: T, y2: h - B, stroke: "#55665f", visibility: "hidden" }, s);
  const hit = el("rect", { x: L, y: T, width: w - L - R, height: h - T - B, fill: "transparent" }, s);
  hover(hit, (e) => {
    const r = s.getBoundingClientRect(), v = x0 + (((e.clientX - r.left) / r.width) * w - L) / (w - L - R) * (x1 - x0);
    const all = [...new Set(xs)], near = all.reduce((a, b) => (Math.abs(b - v) < Math.abs(a - v) ? b : a));
    cross.setAttribute("x1", X(near)); cross.setAttribute("x2", X(near)); cross.setAttribute("visibility", "visible");
    return tipFmt(near, series.map((q) => ({ name: q.name, p: q.points.find((p) => p[0] === near) })).filter((q) => q.p));
  });
  hit.addEventListener("pointerleave", () => cross.setAttribute("visibility", "hidden"));
}

const RAMP = ["#ffffff", "#e3f3ec", "#c0e4d6", "#93d0b9", "#5fb698", "#2f9779", "#0b7a60", "#0b5d4b"];
export function matrix(host, cm, classes, onPick) {
  const c = 52, L = 92, T = 26, n = classes.length, s = svg(host, L + n * c, T + n * c + 62, "Confusion matrix");
  s.setAttribute("role", "group");
  el("text", { x: 0, y: 14 }, s, "True class");
  const cells = [];
  classes.forEach((name, r) => {
    el("text", { x: L - 10, y: T + r * c + c / 2 + 4, "text-anchor": "end" }, s, name);
    el("text", { x: L + r * c + c / 2, y: T + n * c + 20, "text-anchor": "end", transform: `rotate(-35 ${L + r * c + c / 2} ${T + n * c + 20})` }, s, name);
    classes.forEach((guess, k) => {
      const v = cm[r][k];
      const step = v === 0 ? 0 : r === k ? 7 : Math.min(6, 1 + Math.floor(Math.sqrt(v) / 3));
      const g = el("g", { class: "cell", tabindex: r !== k && v ? 0 : -1, role: "button", "aria-label": `${name} labelled ${guess}: ${v}` }, s);
      el("rect", { x: L + k * c + 1, y: T + r * c + 1, width: c - 2, height: c - 2, rx: 4, fill: RAMP[step] }, g);
      el("text", { x: L + k * c + c / 2, y: T + r * c + c / 2 + 5, "text-anchor": "middle", style: `font-size:14px;fill:${step > 4 ? "#fff" : v ? "#15251f" : "#a3b2ab"}` }, g, v);
      hover(g, `${v} of 1,000 ${name} photos\nlabelled ${guess}`);
      const pick = () => { cells.forEach((q) => q.classList.remove("sel")); g.classList.add("sel"); onPick(r, k, v); };
      g.addEventListener("click", pick);
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(); } });
      cells.push(g);
    });
  });
}
