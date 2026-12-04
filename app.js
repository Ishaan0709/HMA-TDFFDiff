/* HMA-TDFFDiff live demo · CPG 2026-151 · TIET
   Everything here runs client-side. Model outputs (prediction masks) were produced by our trained
   PyTorch checkpoints on GPU; all metrics, error maps, noise, FFTs and parameter counts are computed live. */
(() => {
"use strict";
const S = 240;                        // slice resolution
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const COL = { violet: [91, 63, 214], teal: [14, 156, 156], coral: [224, 69, 106], amber: [229, 154, 30] };

/* ---------------- data ---------------- */
const CASES = {
  TDFF: { label: "HMA-TDFFDiff (full model)", hint: "Full model: encoder → time embedding → HMA → TDFF → refinement → head.", reported: [0.9005, 0.9670, 0.9735, 0.8683, 0.7080] },
  HMA:  { label: "DPM + HMA", hint: "Configuration without Fourier fusion (HMA attention only).", reported: [0.0000, 0.0465, 0.9138, 0.8760, 0.9231] },
  CMA:  { label: "DPM + CMA", hint: "Configuration with CBAM-style cross-modal (channel + spatial) attention.", reported: [0.0000, 0.9748, 0.9534, 0.9457, 0.9705] },
};
const DATASETS = {
  2020: { Dice: 0.8878, IoU: 0.7982, Precision: 0.8895, Recall: 0.8861 },
  2021: { Dice: 0.8604, IoU: 0.7551, Precision: 0.7744, Recall: 0.9680, Specificity: 0.9942 },
};
const CM = { TN: 431757148, FP: 2524109, FN: 286513, TP: 8664230 };
const SOTA = [
  ["U-Net", 0.75], ["MedSegDiff (2020)", 0.8289], ["MedSegDiff (2021)", 0.8385], ["3D U-Net (2020)", 0.8859],
  ["BTSegDiff (2021)", 0.8925], ["BTSegDiff (2020)", 0.8931], ["HMA-TDFFDiff (2021)", 0.8604, 1], ["HMA-TDFFDiff (2020)", 0.8878, 1],
];
const TEAM = [
  ["Sneha Gupta", "TEAM LEADER", "Framework implementation; Introduction and Results", "violet"],
  ["Ishaan Sharma", "METHODOLOGY", "Methodology; survey of Transformer models (UNETR, Swin UNETR)", "teal"],
  ["Mehak", "IMPLEMENTATION", "Framework implementation and architecture design", "coral"],
  ["Lovenish Attri", "RELATED WORK", "Related work; survey of U-Net and TransBTS", "amber"],
  ["Sunita", "PRELIMINARIES", "Preliminaries and references; survey of U-Net and MedSegDiff", "violet"],
];

/* ---------------- utils ---------------- */
const loadImg = (src) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });
function imgToGray(img, size = S) {
  const c = document.createElement("canvas"); c.width = c.height = size;
  const x = c.getContext("2d", { willReadFrequently: true }); x.drawImage(img, 0, 0, size, size);
  const d = x.getImageData(0, 0, size, size).data, g = new Float32Array(size * size);
  for (let i = 0; i < g.length; i++) g[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
  return g;
}
const toMask = (g) => { const m = new Uint8Array(g.length); for (let i = 0; i < g.length; i++) m[i] = g[i] > 0.5 ? 1 : 0; return m; };
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
function gaussian(n, seed) { const r = rng(seed), out = new Float32Array(n); for (let i = 0; i < n; i += 2) { const u = Math.max(r(), 1e-12), v = r(), m = Math.sqrt(-2 * Math.log(u)); out[i] = m * Math.cos(2 * Math.PI * v); if (i + 1 < n) out[i + 1] = m * Math.sin(2 * Math.PI * v); } return out; }
const abar = (t) => Math.exp(-0.02 * t);
const fmt = (v, d = 4) => (v === null || Number.isNaN(v)) ? "n/a" : v.toFixed(d);
const fmtInt = (v) => Math.round(v).toLocaleString("en-US");
function resample(src, sw, dw) { // area/bilinear resample of square array
  const out = new Float32Array(dw * dw), s = sw / dw;
  for (let y = 0; y < dw; y++) for (let x = 0; x < dw; x++) {
    if (s >= 1) { // box average
      let acc = 0, n = 0; const x0 = Math.floor(x * s), x1 = Math.floor((x + 1) * s), y0 = Math.floor(y * s), y1 = Math.floor((y + 1) * s);
      for (let yy = y0; yy < Math.max(y1, y0 + 1); yy++) for (let xx = x0; xx < Math.max(x1, x0 + 1); xx++) { acc += src[yy * sw + xx]; n++; }
      out[y * dw + x] = acc / n;
    } else {
      const fx = Math.min((x + 0.5) * s - 0.5, sw - 1), fy = Math.min((y + 0.5) * s - 0.5, sw - 1);
      const x0 = Math.max(0, Math.floor(fx)), y0 = Math.max(0, Math.floor(fy)), x1 = Math.min(sw - 1, x0 + 1), y1 = Math.min(sw - 1, y0 + 1), ax = fx - x0, ay = fy - y0;
      out[y * dw + x] = (1 - ay) * ((1 - ax) * src[y0 * sw + x0] + ax * src[y0 * sw + x1]) + ay * ((1 - ax) * src[y1 * sw + x0] + ax * src[y1 * sw + x1]);
    }
  }
  return out;
}
function pearson(a, b) { let ma = 0, mb = 0; const n = a.length; for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n; let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < n; i++) { const da = a[i] - ma, db = b[i] - mb; sab += da * db; saa += da * da; sbb += db * db; } return saa && sbb ? sab / Math.sqrt(saa * sbb) : 0; }
function drawGray(cv, arr, w, lo = 0, hi = 1, smooth = false) {
  const tmp = document.createElement("canvas"); tmp.width = tmp.height = w; const tx = tmp.getContext("2d"); const im = tx.createImageData(w, w);
  for (let i = 0; i < w * w; i++) { const v = Math.max(0, Math.min(255, ((arr[i] - lo) / (hi - lo)) * 255)); im.data[4 * i] = im.data[4 * i + 1] = im.data[4 * i + 2] = v; im.data[4 * i + 3] = 255; }
  tx.putImageData(im, 0, 0); const cx = cv.getContext("2d"); cx.imageSmoothingEnabled = smooth; cx.clearRect(0, 0, cv.width, cv.height); cx.drawImage(tmp, 0, 0, cv.width, cv.height);
}
function drawMap(cv, arr, w, palette) { // palette: magma-like
  const tmp = document.createElement("canvas"); tmp.width = tmp.height = w; const tx = tmp.getContext("2d"); const im = tx.createImageData(w, w);
  let mx = -Infinity, mn = Infinity; for (const v of arr) { if (v > mx) mx = v; if (v < mn) mn = v; }
  for (let i = 0; i < w * w; i++) { const t = mx > mn ? (arr[i] - mn) / (mx - mn) : 0; const c = palette(t); im.data[4 * i] = c[0]; im.data[4 * i + 1] = c[1]; im.data[4 * i + 2] = c[2]; im.data[4 * i + 3] = 255; }
  tx.putImageData(im, 0, 0); const cx = cv.getContext("2d"); cx.imageSmoothingEnabled = false; cx.drawImage(tmp, 0, 0, cv.width, cv.height);
}
const magma = (t) => { const stops = [[11, 13, 31], [72, 30, 140], [180, 54, 122], [246, 120, 80], [252, 236, 160]]; const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i; return stops[i].map((v, k) => v + (stops[i + 1][k] - v) * f); };
const viridis = (t) => { const stops = [[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]]; const p = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(p)), f = p - i; return stops[i].map((v, k) => v + (stops[i + 1][k] - v) * f); };
function countUp(el, to, dec = 0, ms = 1200) {
  const t0 = performance.now(); const step = (now) => { const p = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - p, 3), v = to * e; el.textContent = dec ? v.toFixed(dec) : fmtInt(v); if (p < 1) requestAnimationFrame(step); }; requestAnimationFrame(step);
}

/* ---------------- metrics ---------------- */
function boundary(m, w) { const pts = []; for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) { const i = y * w + x; if (!m[i]) continue; if (x === 0 || y === 0 || x === w - 1 || y === w - 1 || !m[i - 1] || !m[i + 1] || !m[i - w] || !m[i + w]) pts.push(x, y); } return pts; }
function hd95(a, b, w) {
  const pa = boundary(a, w), pb = boundary(b, w); if (!pa.length || !pb.length) return null;
  const dists = []; const dir = (p, q) => { for (let i = 0; i < p.length; i += 2) { let best = Infinity; for (let j = 0; j < q.length; j += 2) { const dx = p[i] - q[j], dy = p[i + 1] - q[j + 1], d = dx * dx + dy * dy; if (d < best) best = d; } dists.push(Math.sqrt(best)); } };
  dir(pa, pb); dir(pb, pa); dists.sort((x, y) => x - y); return dists[Math.min(dists.length - 1, Math.floor(0.95 * (dists.length - 1)))];
}
function metrics(gt, pr, w = S) {
  let TP = 0, FP = 0, FN = 0, TN = 0; for (let i = 0; i < gt.length; i++) { const g = gt[i], p = pr[i]; if (g && p) TP++; else if (p) FP++; else if (g) FN++; else TN++; }
  const div = (a, b) => b ? a / b : null;
  return { TP, FP, FN, TN, dice: (2 * TP + FP + FN) ? 2 * TP / (2 * TP + FP + FN) : 1, iou: div(TP, TP + FP + FN), prec: div(TP, TP + FP), rec: div(TP, TP + FN), spec: div(TN, TN + FP), hd: hd95(gt, pr, w), ratio: div(TP + FP, TP + FN) };
}

/* ---------------- state ---------------- */
const st = { cfg: "TDFF", k: 3, flair: null, gt: null, pred: null, human: new Uint8Array(S * S), layer: "pred", opacity: 0.6, ran: false, reveal: 1, wipe: 0.5, erasing: false, scored: false, eps: gaussian(S * S, 7) };
const cache = {};
async function loadCase(cfg, k) {
  const key = cfg + k; if (!cache[key]) {
    const p = cfg.toLowerCase() + k;
    const [f, g, pr] = await Promise.all([loadImg(p + "_flair.png"), loadImg(p + "_gt.png"), loadImg(p + "_pred.png")]);
    cache[key] = { flair: imgToGray(f), gt: toMask(imgToGray(g)), pred: toMask(imgToGray(pr)) };
  }
  return cache[key];
}

/* ---------------- viewer ---------------- */
const viewer = $("#viewer"), vx = viewer.getContext("2d"), comp = document.createElement("canvas"); comp.width = comp.height = S; const cx = comp.getContext("2d");
function mix(d, i, c, a) { d[i] = d[i] * (1 - a) + c[0] * a; d[i + 1] = d[i + 1] * (1 - a) + c[1] * a; d[i + 2] = d[i + 2] * (1 - a) + c[2] * a; }
function edge(m, i) { const x = i % S, y = (i / S) | 0; return m[i] && (x === 0 || y === 0 || x === S - 1 || y === S - 1 || !m[i - 1] || !m[i + 1] || !m[i - S] || !m[i + S]); }
function render() {
  if (!st.flair) return;
  const im = cx.createImageData(S, S), d = im.data, a = st.opacity, L = st.layer;
  const revealRow = Math.floor(st.reveal * S);
  for (let i = 0; i < S * S; i++) {
    const j = 4 * i, v = st.flair[i] * 255, y = (i / S) | 0; d[j] = d[j + 1] = d[j + 2] = v; d[j + 3] = 255;
    const g = st.gt[i], p = st.pred[i] && st.ran && y < revealRow;
    if (L === "pred") { if (p) mix(d, j, COL.violet, a); if (st.ran && y < revealRow && edge(st.pred, i)) mix(d, j, [200, 190, 255], 1); }
    else if (L === "gt") { if (g) mix(d, j, COL.teal, a); if (edge(st.gt, i)) mix(d, j, [150, 255, 240], 1); }
    else if (L === "err") { if (!st.ran) { if (g) mix(d, j, COL.teal, a * 0.5); continue; } if (g && p) mix(d, j, COL.teal, a); else if (p) mix(d, j, COL.coral, Math.max(a, 0.75)); else if (g && y < revealRow) mix(d, j, COL.amber, Math.max(a, 0.75)); }
    else if (L === "wipe") { const x = i % S, left = x < st.wipe * S; if (left) { if (g) mix(d, j, COL.teal, a); } else if (p) mix(d, j, COL.violet, a); }
    else if (L === "draw") {
      const h = st.human[i];
      if (st.scored) { if (h && g) mix(d, j, COL.teal, a); else if (h) mix(d, j, COL.coral, Math.max(a, .7)); else if (g) mix(d, j, COL.amber, Math.max(a, .7)); }
      else if (h) mix(d, j, COL.amber, Math.max(a, 0.55));
    }
  }
  cx.putImageData(im, 0, 0);
  vx.imageSmoothingEnabled = true; vx.imageSmoothingQuality = "high"; vx.clearRect(0, 0, viewer.width, viewer.height); vx.drawImage(comp, 0, 0, viewer.width, viewer.height);
  if (L === "wipe") { const x = st.wipe * viewer.width; vx.fillStyle = "#fff"; vx.fillRect(x - 1.5, 0, 3, viewer.height); vx.beginPath(); vx.arc(x, viewer.height / 2, 14, 0, 7); vx.fill(); vx.fillStyle = "#5B3FD6"; vx.font = "bold 14px Inter, sans-serif"; vx.textAlign = "center"; vx.textBaseline = "middle"; vx.fillText("⇆", x, viewer.height / 2 + 1); vx.font = "600 12px Inter"; vx.fillStyle = "#fff"; vx.textAlign = "left"; vx.fillText("Ground truth", 10, 18); vx.textAlign = "right"; vx.fillText("Prediction", viewer.width - 10, 18); }
  legend();
}
function legend() {
  const L = st.layer, el = $("#legend"); const dot = (c, t) => `<span><i style="background:rgb(${COL[c]})"></i>${t}</span>`;
  el.innerHTML = L === "pred" ? dot("violet", "Model prediction") : L === "gt" ? dot("teal", "Expert ground truth") : L === "err" ? dot("teal", "True positive") + dot("coral", "False positive") + dot("amber", "False negative") : L === "wipe" ? dot("teal", "GT (left)") + dot("violet", "Prediction (right)") : st.scored ? dot("teal", "You: correct") + dot("coral", "You: extra") + dot("amber", "You: missed") : dot("amber", "Your outline");
}
function setMetrics(m, reported) {
  $("#mStatus").textContent = "live"; $("#mStatus").className = "pill live";
  countUp($("#mDice"), m.dice, 4, 900);
  $("#mIoU").textContent = fmt(m.iou); $("#mPrec").textContent = fmt(m.prec); $("#mRec").textContent = fmt(m.rec); $("#mSpec").textContent = fmt(m.spec);
  $("#mHD").textContent = m.hd === null ? "n/a" : m.hd.toFixed(2); $("#mVol").textContent = m.ratio === null ? "n/a" : m.ratio.toFixed(2) + "×";
  $("#mCounts").innerHTML = `TP ${fmtInt(m.TP)} · FP ${fmtInt(m.FP)} · FN ${fmtInt(m.FN)}<br>TN ${fmtInt(m.TN)} · tumor = ${(100 * (m.TP + m.FN) / (S * S)).toFixed(2)}% of slice`;
  $("#mReported").innerHTML = `Paper figure (full resolution): <b class="mono">${reported.toFixed(4)}</b> · recomputed here from the 240² masks (±0.02 from image resampling)`;
}
function clearMetrics() { ["#mDice", "#mIoU", "#mPrec", "#mRec", "#mSpec", "#mHD", "#mVol"].forEach((s) => ($(s).textContent = "–")); $("#mCounts").textContent = ""; $("#mReported").textContent = "Press Run to segment this slice."; $("#mStatus").textContent = "waiting"; $("#mStatus").className = "pill"; }

function buildThumbs() {
  const el = $("#thumbs"); el.innerHTML = ""; $("#cfgHint").textContent = CASES[st.cfg].hint;
  for (let k = 1; k <= 5; k++) {
    const b = document.createElement("button"); b.className = "thumb" + (k === st.k ? " on" : ""); b.innerHTML = `<img src="${st.cfg.toLowerCase()}${k}_flair.png" alt="Test slice ${k}"><span>#${k}</span>`;
    b.onclick = () => selectCase(st.cfg, k); el.appendChild(b);
  }
}
async function selectCase(cfg, k) {
  st.cfg = cfg; st.k = k; buildThumbs(); const c = await loadCase(cfg, k); Object.assign(st, { flair: c.flair, gt: c.gt, pred: c.pred, ran: false, reveal: 1, scored: false }); st.human.fill(0);
  $("#humanBox").hidden = true; clearMetrics(); $$(".pstep").forEach((p) => p.classList.remove("done", "active")); $("#pipeTime").textContent = "";
  if (st.layer === "pred" || st.layer === "err") setLayer("gt"); render(); drawPipeStatic(); noiseLab.update(); fourier.update();
}
function setLayer(L) { st.layer = L; $$("#layerTabs button").forEach((b) => b.classList.toggle("on", b.dataset.layer === L)); $("#drawBar").hidden = L !== "draw"; render(); }

/* ---------------- pipeline replay ---------------- */
const pipeT = 50;
function sobel60(fl) { const a = resample(fl, S, 60), o = new Float32Array(3600); for (let y = 1; y < 59; y++) for (let x = 1; x < 59; x++) { const g = (dx, dy) => a[(y + dy) * 60 + x + dx]; const gx = -g(-1, -1) - 2 * g(-1, 0) - g(-1, 1) + g(1, -1) + 2 * g(1, 0) + g(1, 1), gy = -g(-1, -1) - 2 * g(0, -1) - g(1, -1) + g(-1, 1) + 2 * g(0, 1) + g(1, 1); o[y * 60 + x] = Math.hypot(gx, gy); } return o; }
function drawPipeStatic() {
  const cv = $$(".pstep canvas");
  // 1 input (4-sequence stack effect)
  const c0 = cv[0].getContext("2d"); c0.clearRect(0, 0, 120, 120); const t = document.createElement("canvas"); t.width = t.height = 120; drawGray(t, st.flair, S, 0, 1, true);
  [["#E0456A", 18], ["#E59A1E", 12], ["#0E9C9C", 6]].forEach(([c, o]) => { c0.fillStyle = c; c0.globalAlpha = .55; c0.fillRect(o, 0, 120 - 18, 120 - 18); });
  c0.globalAlpha = 1; c0.drawImage(t, 0, 18, 102, 102); c0.font = "bold 10px Inter"; c0.fillStyle = "#fff"; c0.fillText("FLAIR", 4, 114);
  // 2 encoder: 2×2 feature tiles (illustrative)
  const c1 = cv[1].getContext("2d"), so = sobel60(st.flair), bl = resample(resample(st.flair, S, 30), 30, 60), fl60 = resample(st.flair, S, 60); const inv = fl60.map((v) => 1 - v), lap = new Float32Array(3600);
  for (let i = 0; i < 3600; i++) lap[i] = Math.abs(fl60[i] - bl[i]);
  [[so, 0, 0], [bl, 60, 0], [lap, 0, 60], [inv.map((v, i) => v * (fl60[i] > .05 ? 1 : 0)), 60, 60]].forEach(([arr, x, y]) => { const tc = document.createElement("canvas"); tc.width = tc.height = 60; drawMap(tc, arr, 60, viridis); c1.drawImage(tc, x, y, 60, 60); });
  // 3 HMA bars (illustrative fixed squeeze-excite on tile statistics)
  const c2 = cv[2].getContext("2d"); c2.fillStyle = "#0b0d1f"; c2.fillRect(0, 0, 120, 120); const r = rng(st.k * 31 + st.cfg.length); let mean = 0; for (const v of fl60) mean += v; mean /= 3600;
  for (let ch = 0; ch < 64; ch++) { const z = mean * (r() * 4 - 1) + (r() - .5); const w = 1 / (1 + Math.exp(-4 * z)); const h = w * 100; c2.fillStyle = `rgba(${COL.violet.map((v) => v + 60)},${.45 + w * .55})`; c2.fillRect(2 + ch * 1.83, 112 - h, 1.3, h); }
  // 4 noisy mask
  drawNoisy(cv[3], pipeT, true);
  // 5 TDFF spectrum
  const fh = resample(st.flair, S, 64), xt = noisyMask(pipeT), fn = resample(xt, S, 64), sum = new Float32Array(64 * 64); for (let i = 0; i < sum.length; i++) sum[i] = fh[i] + fn[i];
  const re = Float64Array.from(sum), im = new Float64Array(64 * 64); fft2(re, im, 64, false); drawMap(cv[4], logSpec(re, im, 64), 64, magma);
  // 6 prediction (hidden until run)
  const c5 = cv[5].getContext("2d"); c5.fillStyle = "#0b0d1f"; c5.fillRect(0, 0, 120, 120); c5.fillStyle = "#8a8fb0"; c5.font = "600 11px Inter"; c5.textAlign = "center"; c5.fillText("press Run", 60, 64); c5.textAlign = "left";
}
function drawPred(cv) { const t = document.createElement("canvas"); t.width = t.height = S; const tx = t.getContext("2d"), im = tx.createImageData(S, S); for (let i = 0; i < S * S; i++) { const v = st.flair[i] * 255, j = 4 * i; im.data[j] = im.data[j + 1] = im.data[j + 2] = v; im.data[j + 3] = 255; if (st.pred[i]) mix(im.data, j, COL.violet, .75); } tx.putImageData(im, 0, 0); const c = cv.getContext("2d"); c.drawImage(t, 0, 0, 120, 120); }
let running = false;
async function run() {
  if (running || !st.flair) return; running = true; const t0 = performance.now();
  $("#mStatus").textContent = "running"; $("#mStatus").className = "pill run"; $("#runBtn").disabled = true;
  if (st.layer === "gt" || st.layer === "draw") setLayer("pred");
  const steps = $$(".pstep"); steps.forEach((s) => s.classList.remove("done", "active"));
  const sc = $("#scan"); sc.classList.remove("go"); void sc.offsetWidth; sc.classList.add("go");
  for (let i = 0; i < steps.length; i++) { steps[i].classList.add("active"); if (i === 5) drawPred($$(".pstep canvas")[5]); await new Promise((r) => setTimeout(r, 380)); steps[i].classList.remove("active"); steps[i].classList.add("done"); }
  st.ran = true; st.reveal = 0; const r0 = performance.now();
  await new Promise((res) => { const anim = (now) => { st.reveal = Math.min(1, (now - r0) / 650); render(); if (st.reveal < 1) requestAnimationFrame(anim); else res(); }; requestAnimationFrame(anim); });
  const m = metrics(st.gt, st.pred); setMetrics(m, CASES[st.cfg].reported[st.k - 1]);
  $("#pipeTime").textContent = `replay ${((performance.now() - t0) / 1000).toFixed(2)} s · metrics + HD95 computed in ${(performance.now() - r0 - 650).toFixed(0)} ms`;
  running = false; $("#runBtn").disabled = false;
}

/* ---------------- viewer interactions: lens, wipe, draw ---------------- */
const lens = $("#lens"), lx = lens.getContext("2d");
function canvasPos(e) { const r = viewer.getBoundingClientRect(); return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height, r }; }
let painting = false;
function paint(e) { const { x, y } = canvasPos(e), R = +$("#brush").value, cx0 = x * S, cy0 = y * S; for (let yy = Math.floor(cy0 - R); yy <= cy0 + R; yy++) for (let xx = Math.floor(cx0 - R); xx <= cx0 + R; xx++) { if (xx < 0 || yy < 0 || xx >= S || yy >= S) continue; if ((xx - cx0) ** 2 + (yy - cy0) ** 2 <= R * R) st.human[yy * S + xx] = st.erasing ? 0 : 1; } st.scored = false; render(); }
viewer.addEventListener("pointerdown", (e) => { if (st.layer === "draw") { painting = true; viewer.setPointerCapture(e.pointerId); paint(e); } else if (st.layer === "wipe") { painting = true; viewer.setPointerCapture(e.pointerId); st.wipe = canvasPos(e).x; render(); } });
viewer.addEventListener("pointerup", () => (painting = false));
viewer.addEventListener("pointerleave", () => (lens.style.display = "none"));
viewer.addEventListener("pointermove", (e) => {
  const { x, y, r } = canvasPos(e);
  if (painting && st.layer === "draw") return paint(e);
  if (st.layer === "wipe") { if (painting || e.pointerType === "mouse") { st.wipe = Math.max(0, Math.min(1, x)); render(); } return; }
  if (st.layer === "draw") return;
  lens.style.display = "block"; const lw = 160, px = x * r.width, py = y * r.height; lens.style.left = Math.min(r.width - lw, Math.max(0, px - lw / 2)) + "px"; lens.style.top = Math.min(r.height - lw, Math.max(0, py - lw - 20)) + "px";
  const z = 3, sw = viewer.width / z / (r.width / lw) * (r.width / viewer.width) * (viewer.width / r.width); const srcW = lw / z * (viewer.width / r.width);
  lx.imageSmoothingEnabled = false; lx.clearRect(0, 0, lw, lw); lx.drawImage(viewer, x * viewer.width - srcW / 2, y * viewer.height - srcW / 2, srcW, srcW, 0, 0, lw, lw); void sw;
  lx.strokeStyle = "rgba(255,255,255,.7)"; lx.beginPath(); lx.moveTo(lw / 2 - 8, lw / 2); lx.lineTo(lw / 2 + 8, lw / 2); lx.moveTo(lw / 2, lw / 2 - 8); lx.lineTo(lw / 2, lw / 2 + 8); lx.stroke();
});
$("#brush").oninput = () => {};
$("#eraseBtn").onclick = (e) => { st.erasing = !st.erasing; e.target.classList.toggle("solid", st.erasing); };
$("#clearBtn").onclick = () => { st.human.fill(0); st.scored = false; $("#humanBox").hidden = true; render(); };
$("#scoreBtn").onclick = () => {
  const mh = metrics(st.gt, st.human), mm = metrics(st.gt, st.pred); st.scored = true; render();
  const box = $("#humanBox"); box.hidden = false; const win = mh.dice > mm.dice;
  box.innerHTML = `<div class="row"><div><span>Your Dice</span><b class="mono">${fmt(mh.dice)}</b></div><div><span>Model Dice</span><b class="mono">${fmt(mm.dice)}</b></div></div><div class="fine">${win ? "You beat the model on this slice. Expert-level outlining is hard to automate!" : "The model wins this one. It took about 1 second; how long did you take?"} Your HD95: ${mh.hd === null ? "n/a" : mh.hd.toFixed(1) + " px"}.</div>`;
};
$("#opacity").oninput = (e) => { st.opacity = e.target.value / 100; render(); };
$$("#layerTabs button").forEach((b) => (b.onclick = () => { if (b.dataset.layer === "draw" && !st.flair) return; setLayer(b.dataset.layer); }));
$$("#cfgTabs button").forEach((b) => (b.onclick = () => { $$("#cfgTabs button").forEach((x) => x.classList.toggle("on", x === b)); selectCase(b.dataset.cfg, st.cfg === b.dataset.cfg ? st.k : 3); }));
$("#runBtn").onclick = run;

/* ---------------- bring your own masks ---------------- */
const byo = { gt: null, pred: null };
async function readMask(file) { const url = URL.createObjectURL(file); const img = await loadImg(url); const w = Math.min(512, img.naturalWidth); const g = imgToGray(img, w); URL.revokeObjectURL(url); return { m: toMask(g), w }; }
async function byoUpdate() {
  const out = $("#byoOut"); if (!byo.gt || !byo.pred) { out.textContent = byo.gt || byo.pred ? "one image loaded, waiting for the other…" : "waiting for two images…"; return; }
  let p = byo.pred; if (p.w !== byo.gt.w) { const r = resample(Float32Array.from(p.m), p.w, byo.gt.w); p = { m: toMask(r), w: byo.gt.w }; }
  const t0 = performance.now(), m = metrics(byo.gt.m, p.m, byo.gt.w);
  out.innerHTML = `Dice <b>${fmt(m.dice)}</b> · IoU <b>${fmt(m.iou)}</b> · Prec <b>${fmt(m.prec)}</b> · Rec <b>${fmt(m.rec)}</b> · HD95 <b>${m.hd === null ? "n/a" : m.hd.toFixed(2)}</b> px <span class="fine">(${(performance.now() - t0).toFixed(0)} ms, ${byo.gt.w}²)</span>`;
}
$("#byoGT").onchange = async (e) => { if (e.target.files[0]) { byo.gt = await readMask(e.target.files[0]); byoUpdate(); } };
$("#byoPred").onchange = async (e) => { if (e.target.files[0]) { byo.pred = await readMask(e.target.files[0]); byoUpdate(); } };

/* ---------------- FFT ---------------- */
function fft1(re, im, n, inv) {
  for (let i = 1, j = 0; i < n; i++) { let bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) { const ang = (2 * Math.PI / len) * (inv ? 1 : -1), wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) { let cr = 1, ci = 0; for (let j = 0; j < len / 2; j++) { const ur = re[i + j], ui = im[i + j], vr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci, vi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr; re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi; const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr; } } }
  if (inv) for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
}
function fft2(re, im, n, inv) {
  const rr = new Float64Array(n), ri = new Float64Array(n);
  for (let y = 0; y < n; y++) { for (let x = 0; x < n; x++) { rr[x] = re[y * n + x]; ri[x] = im[y * n + x]; } fft1(rr, ri, n, inv); for (let x = 0; x < n; x++) { re[y * n + x] = rr[x]; im[y * n + x] = ri[x]; } }
  for (let x = 0; x < n; x++) { for (let y = 0; y < n; y++) { rr[y] = re[y * n + x]; ri[y] = im[y * n + x]; } fft1(rr, ri, n, inv); for (let y = 0; y < n; y++) { re[y * n + x] = rr[y]; im[y * n + x] = ri[y]; } }
}
function logSpec(re, im, n) { const o = new Float32Array(n * n), h = n / 2; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const sx = (x + h) % n, sy = (y + h) % n, i = sy * n + sx; o[y * n + x] = Math.log1p(Math.hypot(re[i], im[i])); } return o; }

/* ---------------- noise ---------------- */
function noisyMask(t, eps = st.eps) { const a = Math.sqrt(abar(t)), b = Math.sqrt(1 - abar(t)), o = new Float32Array(S * S); for (let i = 0; i < o.length; i++) o[i] = a * st.gt[i] + b * eps[i]; return o; }
function drawNoisy(cv, t, small) { const xt = noisyMask(t); const f = small ? resample(xt, S, 60) : xt; drawGray(cv, f, small ? 60 : S, -1.6, 2.2, false); }

const noiseLab = (() => {
  const sl = $("#nlSlider"); let playing = false, seed = 7;
  function chart(t) {
    const cv = $("#nlChart"), dpr = window.devicePixelRatio || 1, W = 420, H = 170; cv.width = W * dpr; cv.height = H * dpr; const c = cv.getContext("2d"); c.scale(dpr, dpr);
    const pad = { l: 34, r: 10, t: 12, b: 26 }, X = (tt) => pad.l + (Math.log10(tt) / Math.log10(999)) * (W - pad.l - pad.r), Y = (v) => pad.t + (1 - v) * (H - pad.t - pad.b);
    c.strokeStyle = "#E1E5F0"; c.lineWidth = 1; c.font = "10px JetBrains Mono, monospace"; c.fillStyle = "#5B6178";
    [0, .5, 1].forEach((v) => { c.beginPath(); c.moveTo(pad.l, Y(v)); c.lineTo(W - pad.r, Y(v)); c.stroke(); c.fillText(v.toFixed(1), 6, Y(v) + 3); });
    [1, 10, 100, 999].forEach((tt) => c.fillText(tt, X(tt) - 6, H - 8));
    const line = (f, col) => { c.strokeStyle = col; c.lineWidth = 2.2; c.beginPath(); for (let i = 0; i <= 200; i++) { const tt = Math.pow(999, i / 200); const p = [X(tt), Y(f(tt))]; i ? c.lineTo(...p) : c.moveTo(...p); } c.stroke(); };
    line((tt) => abar(tt), "#5B3FD6"); line((tt) => 1 - abar(tt), "#E0456A");
    c.fillStyle = "#5B3FD6"; c.fillText("ᾱt (signal)", W - 120, 24); c.fillStyle = "#E0456A"; c.fillText("1−ᾱt (noise)", W - 120, 38);
    c.strokeStyle = "#171A3A"; c.setLineDash([4, 3]); c.beginPath(); c.moveTo(X(t), pad.t); c.lineTo(X(t), H - pad.b); c.stroke(); c.setLineDash([]);
    c.fillStyle = "#171A3A"; c.beginPath(); c.arc(X(t), Y(abar(t)), 4.5, 0, 7); c.fill();
  }
  function update() {
    if (!st.gt) return; const t = +sl.value; $("#nlT").textContent = t; const ab = abar(t);
    const eps = gaussian(S * S, seed), xt = noisyMask(t, eps), x0 = Float32Array.from(st.gt), fn = resample(xt, S, 60), x060 = resample(x0, S, 60);
    drawGray($("#nlX0"), x0, S, 0, 1); drawGray($("#nlXt"), xt, S, -1.6, 2.2); drawGray($("#nlFN"), fn, 60, -1.6, 2.2);
    const c240 = pearson(xt, x0), c60 = pearson(fn, x060);
    $("#nlAb").textContent = ab.toExponential(3); $("#nlSnr").textContent = (ab / (1 - ab)).toExponential(2); $("#nlCorr").textContent = c240.toFixed(3); $("#nlCorr60").textContent = c60.toFixed(3);
    $("#nlMeter").style.width = Math.max(0, Math.min(100, c60 * 100)) + "%";
    $("#nlMsg").textContent = c60 > .6 ? "Strong leakage: after downsampling, the mask is still clearly visible to the network." : c60 > .2 ? "Partial leakage: the outline is fading, but downsampling averages noise away and keeps a trace of the label." : "Little leakage: the noisy mask is now close to pure noise, the regime an MRI-only model must work in.";
    chart(t);
  }
  sl.oninput = update; $("#nlSeed").onclick = () => { seed = (Math.random() * 1e9) | 0; update(); };
  $("#nlPlay").onclick = (e) => { playing = !playing; e.target.textContent = playing ? "⏸ Pause" : "▶ Animate"; let t = +sl.value; const step = () => { if (!playing) return; t = t <= 2 ? 999 : Math.max(1, Math.round(t * 0.93)); sl.value = t; update(); setTimeout(() => requestAnimationFrame(step), 70); }; step(); };
  return { update };
})();

/* ---------------- Fourier lab ---------------- */
const fourier = (() => {
  const N = 128;
  function update() {
    if (!st.flair) return; const t = +$("#flT").value;
    const fh0 = resample(st.flair, S, N); let m = 0, sd = 0; for (const v of fh0) m += v; m /= fh0.length; for (const v of fh0) sd += (v - m) ** 2; sd = Math.sqrt(sd / fh0.length) || 1;
    const fh = fh0.map((v) => (v - m) / sd), fn = resample(noisyMask(t), S, N);
    const t0 = performance.now();
    const ar0 = Float64Array.from(fh), br0 = Float64Array.from(fn), ar = Float64Array.from(ar0), ai = new Float64Array(N * N), br = Float64Array.from(br0), bi = new Float64Array(N * N); fft2(ar, ai, N, false); fft2(br, bi, N, false);
    const sr = new Float64Array(N * N), si = new Float64Array(N * N); for (let i = 0; i < sr.length; i++) { sr[i] = ar[i] + br[i]; si[i] = ai[i] + bi[i]; } fft2(sr, si, N, true);
    const dt = performance.now() - t0;
    const diff = new Float32Array(N * N), spatial = new Float64Array(N * N); let mx = 0; for (let i = 0; i < diff.length; i++) { spatial[i] = ar0[i] + br0[i]; diff[i] = Math.abs(sr[i] - spatial[i]); if (diff[i] > mx) mx = diff[i]; }
    drawMap($("#flA"), fh, N, viridis); drawMap($("#flAs"), logSpec(ar, ai, N), N, magma); drawMap($("#flBs"), logSpec(br, bi, N), N, magma); drawMap($("#flOut"), Float32Array.from(sr), N, viridis);
    const dcv = $("#flDiff"), dc = dcv.getContext("2d"); drawMap(dcv, diff, N, magma); dc.fillStyle = "rgba(0,0,0,.55)"; dc.fillRect(0, dcv.height - 22, dcv.width, 22); dc.fillStyle = "#fff"; dc.font = "bold 11px JetBrains Mono, monospace"; dc.fillText("max " + mx.toExponential(1), 6, dcv.height - 7);
    $("#flMax").textContent = mx.toExponential(2); $("#flTime").textContent = (dt).toFixed(1) + " ms (3 × 128² FFTs)";
    // weighted (future work)
    const rh = +$("#flKH").value, rn = +$("#flKN").value, wr = new Float64Array(N * N), wi = new Float64Array(N * N);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const fx = Math.min(x, N - x), fy = Math.min(y, N - y), rad = Math.hypot(fx, fy), i = y * N + x; const kh = rad <= rh ? 1 : 0, kn = rad >= rn ? 1 : 0; wr[i] = kh * ar[i] + kn * br[i]; wi[i] = kh * ai[i] + kn * bi[i]; }
    fft2(wr, wi, N, true); drawMap($("#flW"), Float32Array.from(wr), N, viridis);
    let num = 0, den = 0; for (let i = 0; i < wr.length; i++) { num += (wr[i] - spatial[i]) ** 2; den += spatial[i] ** 2; } $("#flWdiff").textContent = (100 * Math.sqrt(num / den)).toFixed(1) + " % (relative RMS)";
  }
  ["#flT", "#flKH", "#flKN"].forEach((s) => ($(s).oninput = update));
  return { update };
})();

/* ---------------- architecture explorer ---------------- */
const res = (i, o) => 9 * i * o + o + 2 * o + 9 * o * o + o + 2 * o + i * o + o;
function blocks(w) {
  const c1 = w, c2 = 2 * w, c3 = 4 * w, r = Math.max(1, Math.round(w / 8));
  return [
    { row: "MRI BRANCH", id: "in", name: "Multimodal input", shape: "4 × 240 × 240", p: 0, col: "teal", d: "Four co-registered MRI sequences (T1, T1ce, T2, FLAIR) of one axial slice, each z-score normalised per slice.", eq: "X ∈ ℝ^(4×240×240)" },
    { id: "e1", name: "Encoder stage 1", shape: `${c1} × 240 × 240`, p: res(4, c1), col: "violet", d: "Residual block R(4→64): the first 3×3 convolution mixes the four modalities, so everything after it is a joint multimodal feature.", eq: "R(F) = ReLU(BN(C3(ReLU(BN(C3 F)))) + C1 F)" },
    { id: "e2", name: "Encoder stage 2", shape: `${c2} × 120 × 120`, p: res(c1, c2), col: "violet", d: "2×2 max-pool, then residual block R(64→128). Enlarges the receptive field.", eq: "F2 = R(MP(F1))" },
    { id: "e3", name: "Encoder stage 3", shape: `${c3} × 60 × 60`, p: res(c2, c3), col: "violet", d: "2×2 max-pool, then residual block R(128→256). This is the deepest and largest stage (about 59% of all parameters).", eq: "F3 = R(MP(F2))" },
    { id: "pj", name: "1×1 projection", shape: `${c1} × 60 × 60`, p: c3 * c1 + c1, col: "violet", d: "1×1 convolution 256→64 gives the encoder output F_E.", eq: "F_E = C1(F3)" },
    { id: "tm", name: "Timestep MLP", shape: `${c1} vector`, p: (c1 + c1) + (c1 * c1 + c1), col: "amber", d: "Two-layer MLP maps the scalar timestep t to a 64-d embedding, broadcast and added to F_E.", eq: "e_t = W_b ReLU(W_a t + b_a) + b_b" },
    { id: "hma", name: "HMA attention", shape: `${c1} × 60 × 60`, p: (c1 * r + r) + (r * c1 + c1), col: "violet", d: "Squeeze-and-excitation channel attention 64→8→64: global average pool, two 1×1 convolutions, sigmoid, then channel re-weighting.", eq: "a = σ(W2 δ(W1 GAP(F_T)))  ;  F_H = a ⊙ F_T" },
    { row: "NOISY-MASK BRANCH", id: "nz", name: "Forward noising", shape: "1 × 240 × 240", p: 0, col: "coral", d: "The mask is corrupted with Gaussian noise using our schedule ᾱ_t = e^(−0.02t). Try it in the Noise lab.", eq: "x_t = √ᾱ_t x_0 + √(1−ᾱ_t) ε" },
    { id: "dn", name: "Down + repeat", shape: `${c1} × 60 × 60`, p: 0, col: "coral", d: "Bilinear downsampling to 60×60 and replication to 64 channels. No learnable parameters.", eq: "F_N = Rep64(Down(x_t))" },
    { row: "FUSION AND OUTPUT", id: "tdff", name: "TDFF", shape: `${c1} × 60 × 60`, p: 0, col: "teal", d: "Fourier fusion: FFT2 of both maps, add, IFFT2, real part. It is equivalent to spatial addition (verified live in the Fourier lab).", eq: "F_F = Re(IFFT2(FFT2(F_H) + FFT2(F_N)))" },
    { id: "rf", name: "Refinement network", shape: `${c1} × 60 × 60`, p: res(c1, c2) + res(c2, c1), col: "violet", d: "Two residual blocks R(64→128) and R(128→64) refine the fused features.", eq: "F_D = R(R(F_F))" },
    { id: "hd", name: "Prediction head", shape: "1 × 240 × 240", p: 9 * c1 + 1, col: "violet", d: "3×3 convolution 64→1, bilinear ×4 upsampling, sigmoid and 0.5 threshold give the tumor mask.", eq: "Ŷ = σ(Up×4(C3 F_D)) > 0.5" },
    { id: "ls", name: "Loss (training)", shape: "scalar", p: 0, col: "coral", d: "Binary cross-entropy + Dice + 0.1 × Sobel edge loss. AdamW, lr 1e-4, weight decay 1e-5, 20 epochs, batch 16.", eq: "L = L_BCE + L_Dice + 0.1 · L_Edge" },
  ];
}
const arch = (() => {
  let width = 64, sel = "e3", animated = false;
  function draw(animate) {
    const B = blocks(width), el = $("#archFlow"); el.innerHTML = "";
    B.forEach((b) => { if (b.row) { const r = document.createElement("div"); r.className = "arch-row-label"; r.textContent = b.row; el.appendChild(r); }
      const d = document.createElement("button"); d.className = "ablock" + (b.id === sel ? " on" : ""); d.dataset.id = b.id;
      d.innerHTML = `<small>${b.shape.includes("vector") || b.shape === "scalar" ? "" : "TENSOR"}</small><b>${b.name}</b><span class="shape">${b.shape}</span><span class="pc" style="background:var(--${b.col}-t);color:var(--${b.col})">${b.p ? fmtInt(b.p) : "0"}</span>`;
      d.onclick = () => { sel = b.id; draw(false); }; el.appendChild(d); });
    const total = B.reduce((s, b) => s + b.p, 0), tEl = $("#paramTotal");
    if (animate) { let acc = 0; const btns = $$(".ablock", el); B.forEach((b, i) => setTimeout(() => { acc += b.p; tEl.textContent = fmtInt(acc); btns[i].classList.add("lit"); if (i === B.length - 1) check(total); }, 120 * i)); }
    else { tEl.textContent = fmtInt(total); check(total); }
    const b = B.find((x) => x.id === sel); $("#archDetail").innerHTML = `<h3>${b.name}</h3><p>${b.d}</p><div class="eq">${b.eq}</div><p class="fine">Output: <code>${b.shape}</code> · Parameters: <code>${fmtInt(b.p)}</code>${total ? ` (${(100 * b.p / total).toFixed(1)}% of model)` : ""}</p>`;
  }
  function check(total) { $("#paramCheck").textContent = width === 64 ? (total === 1561353 ? "✓ exactly matches our PyTorch model (1,561,353)" : "✗ mismatch") : `what-if: ${(total / 1561353).toFixed(2)}× the paper model`; }
  $$("#widthTabs button").forEach((b) => (b.onclick = () => { $$("#widthTabs button").forEach((x) => x.classList.toggle("on", x === b)); width = +b.dataset.w; draw(true); }));
  return { draw, animateOnce() { if (!animated) { animated = true; draw(true); } } };
})();

/* ---------------- results ---------------- */
function bars(el, rows, max = 1, min = 0) {
  el.innerHTML = `<div class="bars">${rows.map(([k, v, ours, col]) => `<div class="bar${ours ? " ours" : ""}"><span>${k}</span><div class="track"><div class="fill" data-w="${((v - min) / (max - min)) * 100}" style="background:${ours ? "" : col || "#B9BFD3"}"></div></div><span class="v">${v.toFixed(4)}</span></div>`).join("")}</div>`;
  requestAnimationFrame(() => setTimeout(() => $$(".fill", el).forEach((f) => (f.style.width = f.dataset.w + "%")), 60));
}
function showDataset(ds) {
  const D = DATASETS[ds]; $("#resBig").innerHTML = `<div><b class="mono" style="color:var(--violet)">${D.Dice.toFixed(4)}</b><span>Dice</span></div><div><b class="mono" style="color:var(--teal)">${D.IoU.toFixed(4)}</b><span>IoU</span></div>`;
  const cols = ["#5B3FD6", "#0E9C9C", "#E59A1E", "#E0456A", "#3A7BD5"]; bars($("#resBars"), Object.entries(D).map(([k, v], i) => [k, v, false, cols[i]]));
}
function confusion() {
  const { TN, FP, FN, TP } = CM, tot = TN + FP + FN + TP;
  const cell = (k, v, bg, fg, tip) => `<div class="cell" style="background:${bg};color:${fg}" title="${tip}"><span>${k}</span><b>${fmtInt(v)}</b><span>${(100 * v / tot).toFixed(2)}%</span></div>`;
  $("#cm").innerHTML = `<div></div><div class="h">Predicted: no tumor</div><div class="h">Predicted: tumor</div>
    <div class="rl">Actual: no tumor</div>${cell("TN", TN, "#2E2390", "#fff", "Background pixels correctly left unmarked")}${cell("FP", FP, "#FCE4EA", "#171A3A", "Healthy pixels marked as tumor (margin over-segmentation)")}
    <div class="rl">Actual: tumor</div>${cell("FN", FN, "#FCF0DB", "#171A3A", "Tumor pixels the model missed")}${cell("TP", TP, "#5B3FD6", "#fff", "Tumor pixels correctly found")}`;
  const dice = 2 * TP / (2 * TP + FP + FN), iou = TP / (TP + FP + FN), mcc = (TP * TN - FP * FN) / Math.sqrt((TP + FP) * (TP + FN) * (TN + FP) * (TN + FN)), spec = TN / (TN + FP), bal = (TP / (TP + FN) + spec) / 2, prev = (TP + FN) / tot;
  $("#cmDerived").innerHTML = [["Dice", dice.toFixed(4)], ["IoU", iou.toFixed(4)], ["MCC", mcc.toFixed(4)], ["Balanced acc.", bal.toFixed(4)], ["Specificity", spec.toFixed(4)], ["Tumor prevalence", (100 * prev).toFixed(2) + "%"]].map(([k, v]) => `<div><b>${v}</b><span>${k}</span></div>`).join("");
}

/* ---------------- hero animation ---------------- */
async function hero() {
  const cv = $("#heroCanvas"), c = cv.getContext("2d"), [f, g] = await Promise.all([loadImg("tdff3_flair.png"), loadImg("tdff3_gt.png")]);
  const fl = imgToGray(f), gt = toMask(imgToGray(g)); const off = document.createElement("canvas"); off.width = off.height = S; const ox = off.getContext("2d");
  let eps = gaussian(S * S, 11), start = performance.now(), cycle = 0; const DUR = 4200, HOLD = 1600;
  const frame = (now) => {
    let e = now - start; if (e > DUR + HOLD) { start = now; e = 0; eps = gaussian(S * S, 11 + ++cycle); }
    const p = Math.min(1, e / DUR), t = Math.max(1, Math.round(999 * Math.pow(1 - p, 2.2))); $("#heroT").textContent = "t = " + t;
    const a = Math.sqrt(abar(t)), b = Math.sqrt(1 - abar(t)), im = ox.createImageData(S, S), d = im.data;
    for (let i = 0; i < S * S; i++) { const j = 4 * i, v = fl[i] * 255; d[j] = d[j + 1] = d[j + 2] = v; d[j + 3] = 255; const x = a * gt[i] + b * eps[i]; const w = Math.max(0, Math.min(1, x)) * (p < 1 ? 0.8 : 0.7); if (w > 0) mix(d, j, p < 1 ? COL.violet : [130, 100, 245], w); if (p >= 1 && edge(gt, i)) mix(d, j, [255, 255, 255], 1); }
    ox.putImageData(im, 0, 0); c.imageSmoothingEnabled = true; c.drawImage(off, 0, 0, cv.width, cv.height);
    if (p >= 1) { c.fillStyle = "rgba(10,12,30,.7)"; c.fillRect(14, cv.height - 46, 252, 32); c.fillStyle = "#fff"; c.font = "600 14px Inter, sans-serif"; c.fillText("Tumor mask recovered (t → 0)", 26, cv.height - 25); }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

/* ---------------- page chrome ---------------- */
function team() { $("#teamGrid").innerHTML = TEAM.map(([n, r, d, c]) => `<div class="card member"><div class="avatar" style="background:var(--${c}-t);color:var(--${c})">${n.split(" ").map((s) => s[0]).join("").slice(0, 2)}</div><b>${n}</b><span class="role">${r}</span><p>${d}</p></div>`).join(""); }
function links() {
  const h = location.hostname, parts = location.pathname.split("/").filter(Boolean);
  const gh = h.endsWith("github.io") ? `https://github.com/${h.split(".")[0]}/${parts[0] || ""}` : "https://github.com/";
  $("#ghLink").href = gh;
  const pptx = new URL("slides.pptx", location.href).href; $("#officeView").href = "https://view.officeapps.live.com/op/view.aspx?src=" + encodeURIComponent(pptx);
}
function modals() {
  const NS = 18; let cur = 0; const dots = $("#deckDots"); dots.innerHTML = Array.from({ length: NS }, (_, i) => `<button aria-label="Slide ${i + 1}"></button>`).join("");
  const show = (i) => { cur = (i + NS) % NS; $("#deckImg").src = `slide-${String(cur + 1).padStart(2, "0")}.jpg`; $("#deckImg").alt = `Presentation slide ${cur + 1}`; $("#deckNum").textContent = `${cur + 1} / ${NS}`; const sn = $("#showNum"); if (sn) sn.textContent = `${cur + 1} / ${NS}`; $$("button", dots).forEach((d, k) => d.classList.toggle("on", k === cur)); const pre = new Image(); pre.src = `slide-${String(((cur + 1) % NS) + 1).padStart(2, "0")}.jpg`; };
  $$("button", dots).forEach((d, k) => (d.onclick = () => show(k))); $("#deckPrev").onclick = () => show(cur - 1); $("#deckNext").onclick = () => show(cur + 1);
  $$("[data-open=slides]").forEach((b) => (b.onclick = () => { show(cur); $("#slidesModal").hidden = false; }));
  // paper reader
  const NP = 23, reader = $("#reader"); let pw = 820, built = false;
  const buildReader = () => { if (built) return; built = true; reader.innerHTML = Array.from({ length: NP }, (_, i) => `<img loading="lazy" src="page-${String(i + 1).padStart(2, "0")}.jpg" alt="Research paper page ${i + 1}" data-p="${i + 1}">`).join("");
    const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) $("#pageNum").textContent = `${e.target.dataset.p} / ${NP}`; }), { root: reader, threshold: 0.5 }); $$("img", reader).forEach((im) => io.observe(im)); };
  const zoom = (d) => { pw = Math.max(420, Math.min(1400, pw + d)); reader.style.setProperty("--pw", pw + "px"); };
  $("#zoomIn").onclick = () => zoom(120); $("#zoomOut").onclick = () => zoom(-120);
  $$("[data-open=paper]").forEach((b) => (b.onclick = () => { buildReader(); $("#paperModal").hidden = false; }));
  // full screen (slides = PowerPoint-style slideshow, paper = full-screen reader)
  const isFS = (box) => document.fullscreenElement === box || box.classList.contains("fake-fs");
  const sync = () => $$(".modal-box").forEach((box) => {
    const on = isFS(box), slides = !!box.closest("#slidesModal");
    box.classList.toggle("show", on && slides);
    const b = box.querySelector("[data-fs]"); if (b) b.textContent = slides ? (on ? "⤢ Exit slideshow" : "▶ Slideshow (full screen)") : (on ? "⤢ Exit full screen" : "⛶ Full screen");
    if (on && slides) poke();
  });
  const fs = (box) => {
    if (document.fullscreenElement) { document.exitFullscreen?.(); return; }
    if (box.classList.contains("fake-fs")) { box.classList.remove("fake-fs"); sync(); return; }
    const req = box.requestFullscreen || box.webkitRequestFullscreen;
    const fallback = () => { box.classList.add("fake-fs"); sync(); };
    if (!req) return fallback();
    try { const p = req.call(box, { navigationUI: "hide" }); if (p && p.then) p.then(sync).catch(fallback); else sync(); } catch (e) { fallback(); }
  };
  const exitFS = () => { if (document.fullscreenElement) document.exitFullscreen?.(); $$(".fake-fs").forEach((x) => x.classList.remove("fake-fs")); sync(); };
  let ctlTimer; const sBox = $("#slidesModal .modal-box");
  function poke() { sBox.classList.add("ctl"); clearTimeout(ctlTimer); ctlTimer = setTimeout(() => sBox.classList.remove("ctl"), 2200); $("#showNum").textContent = $("#deckNum").textContent; }
  sBox.addEventListener("mousemove", () => { if (sBox.classList.contains("show")) poke(); });
  $("#deckImg").addEventListener("click", () => { if (sBox.classList.contains("show")) { show(cur + 1); poke(); } });
  $$("[data-exitfs]").forEach((b) => (b.onclick = exitFS));
  $$("[data-fs]").forEach((b) => (b.onclick = () => fs(b.closest(".modal-box"))));
  document.addEventListener("fullscreenchange", sync); document.addEventListener("webkitfullscreenchange", sync);
  document.addEventListener("keydown", (e) => {
    const open = $$(".modal").find((m) => !m.hidden && m.querySelector("[data-fs]")); if (!open) return;
    const k = e.key, box = open.querySelector(".modal-box");
    if (k.toLowerCase() === "f") { e.stopImmediatePropagation(); fs(box); return; }
    if (k === "Escape" && isFS(box)) { e.stopImmediatePropagation(); exitFS(); return; }
    if (open.id === "slidesModal") {
      if (["ArrowRight", "ArrowDown", "PageDown", " ", "Enter"].includes(k)) { e.preventDefault(); e.stopImmediatePropagation(); show(cur + 1); if (box.classList.contains("show")) poke(); }
      else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(k)) { e.preventDefault(); e.stopImmediatePropagation(); show(cur - 1); if (box.classList.contains("show")) poke(); }
      else if (k === "Home") { e.stopImmediatePropagation(); show(0); } else if (k === "End") { e.stopImmediatePropagation(); show(NS - 1); }
    }
  }, true);
  $$("[data-close]").forEach((b) => (b.onclick = () => { exitFS(); b.closest(".modal").hidden = true; }));
  $$(".modal").forEach((m) => m.addEventListener("click", (e) => { if (e.target === m) m.hidden = true; }));
  $$("img[data-zoom]").forEach((i) => (i.onclick = () => { $("#zoomImg").src = i.src; $("#zoomImg").alt = i.alt; $("#zoomModal").hidden = false; }));
}
const SECTIONS = ["hero", "demo", "architecture", "noise", "fourier", "results", "lessons", "team", "resources"];
function present() {
  let on = false; const btn = $("#presentBtn"), hud = $("#hud");
  const cur = () => { let best = 0, bd = Infinity; SECTIONS.forEach((id, i) => { const d = Math.abs($("#" + id).getBoundingClientRect().top - 70); if (d < bd) { bd = d; best = i; } }); return best; };
  const go = (i) => { i = Math.max(0, Math.min(SECTIONS.length - 1, i)); $("#" + SECTIONS[i]).scrollIntoView({ behavior: "smooth" }); $("#hudLabel").textContent = `${i + 1} / ${SECTIONS.length} · ${$("#" + SECTIONS[i] + " .kicker")?.textContent || "INTRO"}`; };
  const toggle = () => { on = !on; document.body.classList.toggle("presenting", on); hud.hidden = !on; btn.textContent = on ? "■ Exit" : "▶ Present"; if (on) { document.documentElement.requestFullscreen?.().catch(() => {}); go(cur()); } else if (document.fullscreenElement) document.exitFullscreen?.(); };
  btn.onclick = toggle;
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "TEXTAREA"].includes(document.activeElement.tagName) && document.activeElement.type !== "range") return;
    if (e.key === "Escape") $$(".modal").forEach((m) => (m.hidden = true));
    if ($$(".modal").some((m) => !m.hidden)) return;
    if (e.key.toLowerCase() === "p") toggle();
    if (e.key.toLowerCase() === "r" && on) run();
    if (!on) return;
    if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(e.key)) { e.preventDefault(); go(cur() + 1); }
    if (["ArrowLeft", "ArrowUp", "PageUp"].includes(e.key)) { e.preventDefault(); go(cur() - 1); }
  });
}
function observers() {
  const cards = $$(".section .card"); cards.forEach((c) => c.classList.add("reveal"));
  if (!("IntersectionObserver" in window)) { cards.forEach((c) => c.classList.add("in")); return; }
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.08 });
  cards.forEach((c) => io.observe(c));
  const navIO = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { $$(".nav-links a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id)); if (e.target.id === "architecture") arch.animateOnce(); if (e.target.id === "results") { showDataset($(".seg#dsTabs button.on").dataset.ds); bars($("#cmpBars"), SOTA.map(([k, v, o]) => [k, v, !!o]), 1, 0.5); } } }), { rootMargin: "-40% 0px -55% 0px" });
  SECTIONS.forEach((id) => navIO.observe($("#" + id)));
}

/* ---------------- init ---------------- */
$$("#dsTabs button").forEach((b) => (b.onclick = () => { $$("#dsTabs button").forEach((x) => x.classList.toggle("on", x === b)); showDataset(b.dataset.ds); }));
$$("[data-count]").forEach((el) => countUp(el, +el.dataset.count, +(el.dataset.dec || 0), 1600));
team(); links(); modals(); present(); confusion(); arch.draw(false); showDataset("2020"); bars($("#cmpBars"), SOTA.map(([k, v, o]) => [k, v, !!o]), 1, 0.5);
observers(); hero().catch(console.error);
selectCase("TDFF", 3).catch((e) => { console.error(e); $("#mReported").textContent = "Could not load images. Open the site through a web server (e.g. GitHub Pages or `python -m http.server`)."; });
})();
