// Demo page: controls, live images (reference / decoded / error heatmap) and statistics.
"use strict";

const $ = (id) => document.getElementById(id);
const NX = 684, NY = 956;
const TASK_LABELS = {
  compress: "compress (core 1: bands 0-109, pass 1)",
  consume: "consume (core 0: bands 110-119 + coding)",
  reader: "SD reader", TinyUSB: "USB stack", usb_tx: "USB sender", stats: "statistics", main: "main",
  uart_watch: "UART stop watcher", uart_tx: "UART sender (idle)",
};
// heatmap metrics: per pixel, from the decoded line vs the reference (all 120 bands)
const METRICS = {
  sam: { label: "spectral angle", unit: "°", digits: 4, adaptive: true,
         note: "angle between decoded and reference spectrum (larger on dark pixels)" },
  mean: { label: "mean |error|", unit: "", digits: 2, adaptive: true, note: "mean absolute error over the 120 bands" },
  max: { label: "max |error|", unit: "", digits: 0, adaptive: false,
         note: "worst band per pixel: equals the bound almost everywhere, so it shows that the bound holds" },
};

let ws, running = false, view = "true", absNow = -1, fpsNow = 12, metric = "sam";
const refImg = {};                       // mode -> ImageData
const decImg = { true: null, nir: null };
let errImg = null, vals = null, linesIn = 0, scale = { lo: 0, hi: 1 }, dirty = false;

function fmt(v, d = 0) { return v === undefined || v === null || Number.isNaN(v) ? "–" : Number(v).toFixed(d); }
function kb(v) { return v === undefined ? "–" : `${(v / 1024).toFixed(0)} KB`; }
function mb(v) { return v === undefined ? "–" : `${(v / 1e6).toFixed(2)} MB`; }      // decimal MB, as in the report
let dims = { nx: NX, ny: NY, nz: 120 };
const rawBytes = (lines) => lines * dims.nx * dims.nz * 2;                              // 16-bit samples
function dl(el, rows) {
  $(el).innerHTML = rows.map(([k, v, cls]) => `<dt>${k}</dt><dd class="${cls || ""}">${v}</dd>`).join("");
}

function newImages() {
  const c = $("dec").getContext("2d");
  for (const m of ["true", "nir"]) {
    decImg[m] = c.createImageData(NX, NY);
    for (let i = 3; i < decImg[m].data.length; i += 4) decImg[m].data[i] = 255;
  }
  errImg = $("err").getContext("2d").createImageData(NX, NY);
  vals = { max: new Float32Array(NX * NY), mean: new Float32Array(NX * NY), sam: new Float32Array(NX * NY) };
  linesIn = 0;
  scale = { lo: 0, hi: 1 };
  dirty = true;
}

// sequential single-hue ramp (orange); alpha grows with the value; exactly 0 = transparent (lossless)
const STOPS = [[253, 212, 158], [253, 174, 107], [241, 105, 19], [166, 54, 3]];
function heat(v) {
  if (v === 0) return [0, 0, 0, 0];
  const t = Math.max(0, Math.min(1, (v - scale.lo) / Math.max(1e-9, scale.hi - scale.lo)));
  const x = t * (STOPS.length - 1), i = Math.min(STOPS.length - 2, Math.floor(x)), f = x - i;
  const c = STOPS[i].map((a, k) => Math.round(a + (STOPS[i + 1][k] - a) * f));
  return [c[0], c[1], c[2], Math.round(255 * (0.35 + 0.65 * t))];
}

function colorRows(y0, y1) {
  const v = vals[metric], d = errImg.data;
  for (let p = y0 * NX; p < y1 * NX; p++) {
    const c = heat(v[p]);
    d[4 * p] = c[0]; d[4 * p + 1] = c[1]; d[4 * p + 2] = c[2]; d[4 * p + 3] = c[3];
  }
  dirty = true;
}

function percentile(sorted, q) { return sorted.length ? sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))] : 0; }

// colour scale: max -> 0..bound; mean / SAM -> 1st..99th percentile of the values received so far
function updateScale(force) {
  const M = METRICS[metric];
  let lo = 0, hi = Math.max(1, absNow);
  if (M.adaptive && linesIn > 0) {
    const v = vals[metric], sample = [];
    for (let p = 0; p < linesIn * NX; p += 7) sample.push(v[p]);
    sample.sort((a, b) => a - b);
    lo = percentile(sample, 0.01);
    hi = percentile(sample, 0.99);
    if (hi <= lo) hi = lo + (metric === "sam" ? 1e-4 : 0.01);
  }
  const changed = Math.abs(hi - scale.hi) > 0.05 * Math.max(scale.hi, 1e-9) || Math.abs(lo - scale.lo) > 0.05 * Math.max(scale.hi, 1e-9);
  if (force || changed) {
    scale = { lo, hi };
    colorRows(0, linesIn);
  }
  const allZero = linesIn > 0 && absNow < 0;
  $("lg-name").textContent = METRICS[metric].label;
  $("lg-lo").textContent = allZero ? "0" : `${fmt(scale.lo, M.digits)}${M.unit}`;
  $("lg-hi").textContent = allZero ? "0 (lossless: no error)" : `${fmt(scale.hi, M.digits)}${M.unit}`;
  $("lg-note").textContent = M.note + (M.adaptive ? " · colour scale = 1st-99th percentile" : "");
}

function redraw() {
  if (refImg[view]) $("ref").getContext("2d").putImageData(refImg[view], 0, 0);
  if (decImg[view]) $("dec").getContext("2d").putImageData(decImg[view], 0, 0);
  if (errImg) $("err").getContext("2d").putImageData(errImg, 0, 0);
  dirty = false;
}
function frame() { if (dirty) redraw(); requestAnimationFrame(frame); }
requestAnimationFrame(frame);

function onBinary(buf) {
  const b = new Uint8Array(buf);
  if (b[0] === 1) {                                     // reference image
    const mode = b[1] === 0 ? "true" : "nir";
    const ny = b[2] | (b[3] << 8), nx = b[4] | (b[5] << 8);
    const img = $("ref").getContext("2d").createImageData(nx, ny);
    for (let p = 0, q = 6; p < nx * ny; p++, q += 3) {
      img.data[4 * p] = b[q]; img.data[4 * p + 1] = b[q + 1]; img.data[4 * p + 2] = b[q + 2]; img.data[4 * p + 3] = 255;
    }
    refImg[mode] = img;
    dirty = true;
  } else if (b[0] === 2) {                              // one decoded line
    const y = b[1] | (b[2] << 8);
    let q = 3;
    for (const m of ["true", "nir"]) {
      const d = decImg[m].data;
      for (let x = 0, o = 4 * y * NX; x < NX; x++, o += 4, q += 3) { d[o] = b[q]; d[o + 1] = b[q + 1]; d[o + 2] = b[q + 2]; }
    }
    const qMax = q, qMean = q + NX, qSam = q + 3 * NX;
    for (let x = 0, p = y * NX; x < NX; x++, p++) {
      vals.max[p] = b[qMax + x];
      vals.mean[p] = (b[qMean + 2 * x] | (b[qMean + 2 * x + 1] << 8)) / 100;
      vals.sam[p] = (b[qSam + 2 * x] | (b[qSam + 2 * x + 1] << 8)) / 1e5;
    }
    linesIn = Math.max(linesIn, y + 1);
    if (linesIn === 8 || linesIn % 32 === 0) updateScale(linesIn === 8);
    colorRows(y, y + 1);
    dirty = true;
  }
}

function showStats(s, local) {
  if (!s) return;
  const ny = s.ny || NY;
  $("bar").style.width = `${(100 * (s.lines || 0) / ny).toFixed(1)}%`;
  const behind = s.backlog > 2;
  dl("s-rt", [
    ["lines compressed", `${s.lines} / ${ny}`],
    ["elapsed", `${fmt(s.t, 1)} s of ${fmt(ny / fpsNow, 1)} s`],
    ["frame rate now", `${fmt(s.fps_now, 1)} fps (target ${fpsNow})`],
    ["status", behind ? `behind by ${s.backlog} lines` : "real time", behind ? "warn" : "good"],
    ["lines waiting (max)", `${s.backlog} (${s.max_backlog})`],
    ["late lines", `${s.late}`],
    ["lines read from SD", `${s.read}`],
  ]);
  const orig = rawBytes(s.lines || 0);
  dl("s-comp", [
    ["original capture", `${mb(rawBytes(dims.ny))} (${dims.nx} × ${dims.ny} × ${dims.nz} × 16 bit)`],
    ["original input rate", `${fmt(dims.nx * dims.nz * 2 * fpsNow * 8 / 1e6, 1)} Mbit/s at ${fpsNow} fps`],
    ["bits / sample", fmt(s.bps, 3)],
    ["compression ratio", s.bps ? `${fmt(16 / s.bps, 2)} : 1` : "–"],
    ["output rate", `${fmt(s.out_MBps * 8, 2)} Mbit/s`],
    ["original so far", mb(orig)],
    ["compressed so far", `${mb(s.bytes)}${orig ? ` (${fmt(100 * s.bytes / orig, 1)}% of the original)` : ""}`],
    ["USB sent", `${mb(s.usb_bytes)} · ${fmt(s.usb_MBps * 8, 2)} Mbit/s`],
    ["USB buffer (max)", `${s.usb_ring_kb} KB (${s.usb_ring_max_kb} KB)`],
  ]);
  // busy = work + busy-waiting (the two encoder cores spin while waiting for each other)
  const clamp = (v) => Math.max(0, Math.min(100, v || 0));
  const cores = [["core 0", s.core0_busy, s.core0_wait], ["core 1", s.core1_busy, s.core1_wait]];
  $("cores").innerHTML = cores.map(([n, busy, wait]) => {
    const w = clamp(wait), work = clamp((busy || 0) - w);
    return `<div class="core"><span>${n}</span><div class="meter">` +
      `<div class="work" style="width:${work}%"></div><div class="wait" style="width:${w}%"></div></div>` +
      `<span>${fmt(work, 0)}%</span></div>`;
  }).join("") + `<div class="core-legend"><i class="sw work"></i>work <i class="sw wait"></i>busy-waiting</div>`;
  dl("s-cpu", [
    ["encoder work", `${fmt(s.enc_cps, 1)} cycles / sample`],
    ["encoder busy-waiting", `${fmt(s.enc_wait_cps, 1)} cycles / sample`],
    [`budget at ${fpsNow} fps`, `${fmt(s.budget_cps, 0)} cycles / sample`],
    ["budget used", s.budget_cps ? `${fmt(100 * (s.enc_cps || 0) / s.budget_cps, 0)}%` : "–"],
  ]);
  const tasks = Object.keys(s).filter((k) => k.startsWith("task_")).map((k) => [k.slice(5), s[k]])
    .sort((a, b) => b[1] - a[1]);
  $("tasks").querySelector("tbody").innerHTML =
    tasks.map(([n, v]) => `<tr><td>${TASK_LABELS[n] || n}</td><td>${fmt(v, 1)}</td></tr>`).join("");
  dl("s-mem", [
    ["internal RAM free", kb(s.int_free)],
    ["internal RAM lowest", kb(s.int_min)],
    ["largest internal block", kb(s.int_largest)],
    ["PSRAM free", mb(s.psram_free)],
    ["PSRAM lowest", mb(s.psram_min)],
  ]);
  if (local) showLocal(local);
}

function showLocal(l) {
  let exact;
  if (l.byte_exact === true) exact = l.stopped ? [`identical up to the stop (${mb(l.compared_bytes)})`, "good"] : ["identical to the laptop encoder", "good"];
  else if (l.byte_exact === false) exact = ["DIFFERS", "bad"];
  else if (l.stream_check === "match") exact = ["matching so far", "good"];
  else if (l.stream_check === "mismatch") exact = [`differs at byte ${l.mismatch_at}`, running ? "warn" : "bad"];
  else exact = ["laptop reference encoding…", ""];
  const bound = absNow < 0 ? 0 : absNow;
  dl("s-ver", [
    ["lines decoded", `${l.dec_lines}`],
    ["stream received", mb(l.rx_bytes)],
    ["compressed stream", exact[0], exact[1]],
    ["max error", `${l.max_err} (bound ${absNow < 0 ? "0, lossless" : bound})`, l.max_err <= bound ? "good" : "bad"],
    ["samples changed", `${(l.changed_samples || 0).toLocaleString()}`],
    ["pixels over the bound", `${l.over_bound}`, l.over_bound ? "bad" : "good"],
    ["PSNR (all bands)", l.psnr === null ? "∞ (lossless)" : `${fmt(l.psnr, 2)} dB`],
  ]);
}

let lastBoard = null;
function onMessage(m) {
  switch (m.type) {
    case "hello": {
      $("capture").innerHTML = Object.entries(m.captures).map(([k, v]) => `<option value="${k}">${v}</option>`).join("");
      $("abs").innerHTML = m.errors.map((e) => `<option value="${e}">${e < 0 ? "Lossless" : `Max error ${e}`}</option>`).join("");
      $("fps").min = m.fps_range[0];
      $("fps").max = m.fps_range[1];
      if (!$("fps").dataset.touched) $("fps").value = m.fps;
      const ok = m.board_ok && !m.board_error;
      $("conn").textContent = ok ? `board connected (${m.ports.join(", ")})` : (m.board_error || "board not connected");
      $("conn").className = `pill ${ok ? "ok" : "bad"}`;
      setRunning(m.running);
      break;
    }
    case "running": setRunning(true); break;
    case "idle": setRunning(false); break;
    case "phase": $("phase").textContent = m.msg; break;
    case "error": $("phase").textContent = `Error: ${m.msg}`; break;
    case "begin_local":
      absNow = m.abs;
      fpsNow = m.fps;
      dims = { nx: m.nx, ny: m.ny, nz: m.nz };
      $("size").textContent = `original ${mb(rawBytes(m.ny))}`;
      $("bands").textContent = `(${m.label})`;
      updateScale(true);
      break;
    case "begin": $("phase").textContent = `compressing on the ESP32-S3 at ${fpsNow} fps…`; break;
    case "stats": lastBoard = m.board; showStats(m.board, m.board); break;
    case "local": showLocal(m); break;
    case "end": {
      const e = m.board || {};
      if (lastBoard) showStats({ ...lastBoard, lines: e.lines || lastBoard.lines }, null);
      updateScale(true);
      showLocal(m.local);
      const what = e.stopped ? `stopped after ${e.lines} lines: ${fmt(e.wall_s, 2)} s`
        : `done: ${fmt(e.wall_s, 2)} s for a ${fmt(e.capture_s, 2)} s capture`;
      const origEnd = rawBytes(e.lines || dims.ny);
      $("phase").textContent = `${what}, ${mb(e.bytes)} from ${mb(origEnd)} original, ` +
        `${fmt(e.bps, 3)} bits/sample (${fmt(e.ratio, 2)}:1), ` +
        `${e.late_lines} late lines, max ${e.max_backlog} lines waiting`;
      break;
    }
  }
}

function setRunning(r) {
  running = r;
  $("run").disabled = r;
  $("stop").disabled = !r;
  for (const id of ["capture", "abs", "fps"]) $(id).disabled = r;
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (ev) => (typeof ev.data === "string" ? onMessage(JSON.parse(ev.data)) : onBinary(ev.data));
  ws.onclose = () => { $("conn").textContent = "server disconnected, retrying…"; $("conn").className = "pill bad"; setTimeout(connect, 1500); };
}

function fpsHint() {
  const f = Number($("fps").value);
  $("fps-hint").textContent = f <= 12 ? "real time for every setting"
    : f <= 18 ? "real time for max error ≥ 4 (lossless is limited by USB to ~12 fps)"
    : f <= 22 ? "real time for max error ≥ 8 (HYPSO-1 in orbit: 22 fps)"
    : "faster than the ESP32-S3 can compress: the run falls behind";
}

$("run").onclick = () => {
  newImages();
  for (const k of ["s-rt", "s-comp", "s-cpu", "s-mem", "s-ver"]) $(k).innerHTML = "";
  $("cores").innerHTML = "";
  $("tasks").querySelector("tbody").innerHTML = "";
  $("bar").style.width = "0";
  absNow = Number($("abs").value);
  fpsNow = Math.max(1, Math.min(30, Math.round(Number($("fps").value) || 12)));
  $("fps").value = fpsNow;
  updateScale(true);
  ws.send(JSON.stringify({ cmd: "run", capture: $("capture").value, abs: absNow, fps: fpsNow }));
};
$("stop").onclick = () => ws.send(JSON.stringify({ cmd: "stop" }));
$("fps").oninput = () => { $("fps").dataset.touched = "1"; fpsHint(); };
$("view").onchange = (e) => { view = e.target.value; dirty = true; };
$("metric").onchange = (e) => { metric = e.target.value; updateScale(true); };
$("heat").onchange = (e) => { $("err").style.display = e.target.checked ? "block" : "none"; };
$("opacity").oninput = (e) => { $("err").style.opacity = e.target.value / 100; };
$("err").style.opacity = 0.85;
fpsHint();
newImages();
updateScale(true);
connect();
