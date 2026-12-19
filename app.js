// HemaScope: on-device malaria screening. A YOLO detector runs in the browser with onnxruntime-web.
'use strict';

const SIZE = 1024;                       // the model's input is SIZE x SIZE
const NAMES = ['rbc', 'wbc', 'infected'];
const MIN_CONF = [0.25, 0.25, 0.05];     // lowest confidence kept, per class (infected = screening threshold)
const POSITIVE_CONF = 0.25;              // an infected cell at or above this makes the sample POSITIVE
const UNSURE_CONF = 0.40;                // infected cells below this are "uncertain, check by eye"
const MIN_CELL_PX = 50;                  // red cells narrower than this in the photo = low resolution
const COLORS = { rbc: '#14b8a6', wbc: '#6366f1', infected: '#ef4444', abn: '#f59e0b' };
// How a box is drawn: in the shapes-only test an "infected" call is ignored; an abnormal shape is amber.
function kind(b) {
  if (b.cls === 'infected' && mode !== 'anaemia') return 'infected';
  if (b.cls === 'wbc') return 'wbc';
  return b.shape && b.shape !== 'normal' ? 'abn' : 'rbc';
}

const $ = (id) => document.getElementById(id);
let session = null, lang = 'en', fields = [], cur = 0, slide = null, expert = null, metrics = null;
let shapeSession = null, shapeMetrics = null, mode = 'malaria';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});

// ---------- shell: pages, network, ids ----------
const PAGES = { analyse: 'New analysis', batch: 'Batch analysis', worklist: 'Worklist', performance: 'Model performance', about: 'About' };
function route() {
  const first = !localStorage.getItem('hs-entered') && !location.hash;
  $('home').hidden = !(first || location.hash === '#home');
  if (!$('home').hidden) { $('home').scrollTop = 0; return; }
  const p = (location.hash.slice(1) || 'analyse');
  const page = PAGES[p] ? p : 'analyse';
  for (const k in PAGES) $(`page-${k}`).hidden = k !== page;
  document.querySelectorAll('.nav a').forEach((a) => a.classList.toggle('on', a.hash === `#${page}`));
  $('pageTitle').textContent = PAGES[page];
  if (page === 'worklist') renderWorklist();
  if (page === 'analyse') maybeTour('intake');
}
addEventListener('hashchange', route);
document.querySelectorAll('.enter').forEach((b) => b.onclick = () => {
  localStorage.setItem('hs-entered', '1');
  if (location.hash === '#analyse') route(); else location.hash = 'analyse';
});
document.querySelectorAll('.home a[href^="#h-"]').forEach((a) => a.onclick = (e) => {
  e.preventDefault(); $(a.hash.slice(1)).scrollIntoView({ behavior: 'smooth' });
});
// one line of the home page's accuracy list: big number, what it is, what it means
const stat = (v, k, d) => `<div class="h-stat"><b>${v}</b><span>${k}</span><small>${d}</small></div>`;

function setNet() {
  $('net').textContent = navigator.onLine ? 'Online' : 'Offline, still working';
  $('netDot').classList.toggle('off', !navigator.onLine);
}
addEventListener('online', setNet); addEventListener('offline', setNet);

function newSampleId() {
  const d = new Date(), n = Number(localStorage.getItem('hs-seq') || 0) + 1;
  localStorage.setItem('hs-seq', n);
  $('sampleId').value = `HS-${d.toISOString().slice(0, 10).replace(/-/g, '')}-${String(n).padStart(4, '0')}`;
}

// ---------- loading ----------
async function loadModel() {
  try {
    session = await ort.InferenceSession.create(`model/model.onnx?v=${metrics ? `${metrics.model}-${metrics.mAP50}` : 0}`, { executionProviders: ['wasm'] });
    $('modelTag').textContent = `Model ${metrics ? metrics.model : 'YOLO'} · ready`;
  } catch { $('modelTag').textContent = 'Model not installed'; }
  if (shapeMetrics) try {
    shapeSession = await ort.InferenceSession.create(`model/shapes.onnx?v=${shapeMetrics.overall_accuracy}`, { executionProviders: ['wasm'] });
    $('modelTag').textContent += ' · shapes ready';
  } catch {}
}

async function loadExtras() {
  try {
    metrics = await (await fetch('model/metrics.json')).json();
    showMetrics(metrics);
  } catch {}
  try {
    const samples = await (await fetch('model/samples/samples.json')).json();
    // Each slide shows the expert's answer next to the AI's real answer (recorded in samples.json),
    // including the ones the AI gets wrong.
    const mal = samples.map((s) => {
      const e = s.expert.infected, a = s.ai || {};
      const [ok, word] = e ? { pos: ['good', 'caught'], poss: ['meh', 'only "possible"'], neg: ['bad', 'missed'] }[a.verdict] || ['', '']
        : { neg: ['good', 'clear'], poss: ['meh', '"possible"'], pos: ['bad', 'false alarm'] }[a.verdict] || ['', ''];
      return { s, ok, line: `Expert ${e || 'none'} · AI ${a.infected ?? '?'}`, word };
    });
    $('gallery').innerHTML = `<div class="gal-h">Malaria slides <span>AI agrees on ${mal.filter((m) => m.ok === 'good').length} of ${mal.length}; misses shown on purpose</span></div>`;
    mal.forEach((m, i) => addRef(`model/samples/${m.s.file}`, `REF-${i + 1}`, m.line, m.ok, m.word, m.s.expert, 'malaria'));
  } catch { $('gallery').innerHTML = '<p class="hint">Reference slides appear once the model is installed.</p>'; }
  try {
    shapeMetrics = await (await fetch('model/shapes_metrics.json')).json();
    const shapeSamples = await (await fetch('model/shapes_samples/samples.json')).json();
    const shp = shapeSamples.map((s) => {
      const top = Object.entries(s.expert).sort((a, b) => b[1] - a[1])[0][0], ai = s.ai ? s.ai.top : '';
      const name = (k) => (SHAPE_INFO[k] ? SHAPE_INFO[k][0].toLowerCase() : '?');
      return { s, ok: top === ai ? 'good' : 'bad', line: `Expert: ${name(top)} · AI: ${name(ai)}`, word: top === ai ? 'agrees' : 'differs' };
    });
    $('gallery').insertAdjacentHTML('beforeend', `<div class="gal-h">Anaemia &amp; thalassaemia slides <span>main shape matches on ${shp.filter((m) => m.ok === 'good').length} of ${shp.length}</span></div>`);
    shp.forEach((m, i) => addRef(`model/shapes_samples/${m.s.file}`, `RBC-${i + 1}`, m.line, m.ok, m.word, m.s.expert, 'anaemia'));
    showShapeMetrics(shapeMetrics);
  } catch {}
}
function addRef(src, name, label, ok, word, exp, panel) {
  const b = document.createElement('button');
  b.className = 'slide';
  b.innerHTML = `<img src="${src}" alt="Reference slide ${name}" loading="lazy">` +
    `<span><b>${name}</b> <em class="agree ${ok}">${ok === 'good' ? '✓' : ok === 'bad' ? '✗' : '~'} ${word}</em><br>${label}</span>`;
  b.onclick = async () => { $('panel').value = panel; run([{ img: await loadImage(src), name }], exp); };
  $('gallery').appendChild(b);
}

function loadImage(src) {
  return new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src; });
}

async function fromFiles(list) {
  const files = [...list].filter((f) => f.type.startsWith('image/'));
  if (!files.length) return;
  run(await Promise.all(files.map(async (f) => ({ img: await loadImage(URL.createObjectURL(f)), name: f.name }))), null);
}
$('file').onchange = (e) => fromFiles(e.target.files);
$('cam').onchange = (e) => fromFiles(e.target.files);
const drop = $('drop');
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add('over'); };
drop.ondragleave = () => drop.classList.remove('over');
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove('over'); fromFiles(e.dataTransfer.files); };

// ---------- the model ----------
function toTensor(img) {
  const scale = Math.min(SIZE / img.width, SIZE / img.height);
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  const padX = (SIZE - w) / 2, padY = (SIZE - h) / 2;
  const c = document.createElement('canvas'); c.width = c.height = SIZE;
  const g = c.getContext('2d');
  g.fillStyle = 'rgb(114,114,114)'; g.fillRect(0, 0, SIZE, SIZE);
  g.drawImage(img, padX, padY, w, h);
  const px = g.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE, t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) { t[i] = px[i * 4] / 255; t[n + i] = px[i * 4 + 1] / 255; t[2 * n + i] = px[i * 4 + 2] / 255; }
  return { tensor: new ort.Tensor('float32', t, [1, 3, SIZE, SIZE]), scale, padX, padY };
}

function iou(a, b) {
  const x = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const y = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = x * y;
  return inter / ((a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}
function nms(boxes, limit = 0.45) {
  boxes.sort((a, b) => b.conf - a.conf);
  const keep = [];
  for (const b of boxes) if (!keep.some((k) => k.cls === b.cls && iou(k, b) > limit)) keep.push(b);
  return keep;
}

async function detect(img, prep) {
  const { tensor, scale, padX, padY } = prep;
  const out = await session.run({ [session.inputNames[0]]: tensor });
  const o = out[session.outputNames[0]], d = o.data, N = o.dims[2], k = o.dims[1] - 4;
  const boxes = [];
  for (let i = 0; i < N; i++) {
    let cls = 0, conf = d[4 * N + i];
    for (let c = 1; c < k; c++) if (d[(4 + c) * N + i] > conf) { conf = d[(4 + c) * N + i]; cls = c; }
    // Screening: an infected cell often scores a little higher as "red cell". If its infected
    // score passes the screening threshold, call it infected anyway, so it is not missed.
    const infScore = d[6 * N + i];
    if (cls !== 2 && infScore >= MIN_CONF[2]) { cls = 2; conf = infScore; }
    if (conf < MIN_CONF[cls]) continue;
    const cx = (d[i] - padX) / scale, cy = (d[N + i] - padY) / scale;
    const w = d[2 * N + i] / scale, h = d[3 * N + i] / scale;
    boxes.push({ cls: NAMES[cls], conf, x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
  }
  let kept = nms(boxes);
  const inf = kept.filter((b) => b.cls === 'infected');   // an infected cell is also a red cell:
  kept = kept.filter((b) => b.cls !== 'rbc' || !inf.some((f) => iou(f, b) > 0.5)); // drop the duplicate box
  return kept;
}

// Thorough check: the AI looks at the photo 4 ways (as is, mirrored left-right, upside down, both).
// Each view gives one box per cell; boxes for the same cell are merged and the scores averaged,
// so a cell missed in one view can still be found in the others, and one-off flukes are dropped.
const VIEWS = [[0, 0], [1, 0], [0, 1], [1, 1]];
let TTA_AGG = 'max', TTA_MIN_VIEWS = 2;   // tested on the reference slides: 'max' caught one more slide, no new false alarms
function flipTensor(src, fx, fy) {
  const n = SIZE * SIZE, out = new Float32Array(src.length);
  for (let c = 0; c < 3; c++) for (let y = 0; y < SIZE; y++) {
    const sy = fy ? SIZE - 1 - y : y;
    for (let x = 0; x < SIZE; x++) out[c * n + y * SIZE + x] = src[c * n + sy * SIZE + (fx ? SIZE - 1 - x : x)];
  }
  return new ort.Tensor('float32', out, [1, 3, SIZE, SIZE]);
}
async function detectViews(img, prep, views = VIEWS) {
  const { tensor, scale, padX, padY } = prep, per = [];
  for (const [fx, fy] of views) {
    const t = fx || fy ? flipTensor(tensor.data, fx, fy) : tensor;
    const o = (await session.run({ [session.inputNames[0]]: t }))[session.outputNames[0]], d = o.data, N = o.dims[2];
    const cand = [];
    for (let i = 0; i < N; i++) {
      const s = [d[4 * N + i], d[5 * N + i], d[6 * N + i]];
      if (s[0] < MIN_CONF[0] && s[1] < MIN_CONF[1] && s[2] < MIN_CONF[2]) continue;
      let cx = d[i], cy = d[N + i]; if (fx) cx = SIZE - cx; if (fy) cy = SIZE - cy;
      cx = (cx - padX) / scale; cy = (cy - padY) / scale;
      const w = d[2 * N + i] / scale, h = d[3 * N + i] / scale;
      cand.push({ s, conf: Math.max(s[0], s[1], s[2] * 2), x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2 });
    }
    cand.sort((a, b) => b.conf - a.conf);                     // one box per cell in this view
    const keep = [];
    for (const b of cand) if (!keep.some((k) => iou(k, b) > 0.45)) keep.push(b);
    per.push(keep);
  }
  const cells = [];                                           // group the views' boxes cell by cell
  per.forEach((list, v) => list.forEach((b) => {
    const c = cells.find((x) => !x.views.has(v) && iou(x.box, b) > 0.5);
    if (c) { c.items.push(b); c.views.add(v); } else cells.push({ box: b, items: [b], views: new Set([v]) });
  }));
  const k = views.length, out = [];
  for (const c of cells) {
    if (c.views.size < Math.min(TTA_MIN_VIEWS, k)) continue;
    const sc = [0, 1, 2].map((j) => TTA_AGG === 'max' ? Math.max(...c.items.map((b) => b.s[j])) : c.items.reduce((a, b) => a + b.s[j], 0) / k);
    const avg = (key) => c.items.reduce((a, b) => a + b[key], 0) / c.items.length;
    let cls = sc[1] > sc[0] ? 1 : 0, conf = sc[cls];
    if (sc[2] >= MIN_CONF[2]) { cls = 2; conf = sc[2]; }        // same screening rule as before
    if (conf < MIN_CONF[cls]) continue;
    out.push({ cls: NAMES[cls], conf, x1: avg('x1'), y1: avg('y1'), x2: avg('x2'), y2: avg('y2') });
  }
  return out;
}

// ---------- red-cell shapes (anaemia & thalassaemia module) ----------
const SHAPE_SIZE = 96;
const SHAPE_INFO = {
  normal: ['Normal', 'Round, even pink cell with a pale centre.'],
  target: ['Target cell', 'Bull\'s-eye look. Common in thalassaemia and liver disease.'],
  hypochromia: ['Pale (hypochromic)', 'Too little haemoglobin. Iron deficiency or thalassaemia.'],
  microcyte: ['Small (microcyte)', 'Smaller than normal. Iron deficiency or thalassaemia.'],
  macrocyte: ['Large (macrocyte)', 'Bigger than normal. Vitamin B12 or folate deficiency.'],
  spherocyte: ['Spherocyte', 'Small, round, no pale centre. Hereditary spherocytosis or immune haemolysis.'],
  elliptocyte: ['Elliptocyte', 'Long oval. Hereditary elliptocytosis; some in iron deficiency.'],
  ovalocyte: ['Ovalocyte', 'Egg-shaped. Seen in several anaemias.'],
  stomatocyte: ['Stomatocyte', 'Slit-like pale centre. Liver disease, alcohol, inherited.'],
  teardrop: ['Teardrop cell', 'Tear shape. Bone-marrow problems.'],
  burr: ['Burr cell', 'Spiky edge. Kidney disease, or a drying artefact.'],
  schistocyte: ['Fragment (schistocyte)', 'Broken cell. Can mean serious haemolysis: urgent review.'],
};
// [name, shapes, share of cells that raises a flag]
const PATTERNS = [
  ['thal', ['target', 'hypochromia', 'microcyte'], 0.10],
  ['sphero', ['spherocyte'], 0.10],
  ['ellipto', ['elliptocyte', 'ovalocyte'], 0.15],
  ['schisto', ['schistocyte'], 0.12],   // the AI over-calls fragments ~2x vs experts, so the bar is higher
  ['macro', ['macrocyte'], 0.10],
  ['tear', ['teardrop'], 0.05],
];
const MIN_SHAPE_CELLS = 20;

async function classifyShapes(img, boxes) {
  // skip white cells and cells cut off by the photo's edge (a half cell looks like a fragment)
  const e = 3, cells = boxes.filter((b) => b.cls !== 'wbc' && b.x1 > e && b.y1 > e && b.x2 < img.width - e && b.y2 < img.height - e);
  if (!shapeSession || !cells.length) return;
  // Crop size exactly as in training: 1.4 x the median distance from each cell to its nearest neighbour.
  const ctr = boxes.filter((b) => b.cls !== 'wbc').map((b) => [(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2]);
  const nn = ctr.map(([x, y], i) => Math.min(...ctr.map(([u, v], j) => (i === j ? 1e9 : Math.hypot(x - u, y - v))))).sort((a, b) => a - b);
  const width = Math.max(cells[0].x2 - cells[0].x1, cells[0].y2 - cells[0].y1) * 1.4;
  const crop = 2 * Math.floor(Math.min(160, Math.max(40, ctr.length > 1 ? nn[nn.length >> 1] * 1.4 : width)) / 2), S = SHAPE_SIZE, n = S * S;
  const c = document.createElement('canvas'); c.width = c.height = S;
  const g = c.getContext('2d', { willReadFrequently: true });
  const t = new Float32Array(cells.length * 3 * n);
  cells.forEach((b, k) => {
    const cx = (b.x1 + b.x2) / 2, cy = (b.y1 + b.y2) / 2;
    g.fillStyle = '#000'; g.fillRect(0, 0, S, S);
    g.drawImage(img, cx - crop / 2, cy - crop / 2, crop, crop, 0, 0, S, S);
    const px = g.getImageData(0, 0, S, S).data, o = k * 3 * n;
    for (let i = 0; i < n; i++) { t[o + i] = px[i * 4] / 255; t[o + n + i] = px[i * 4 + 1] / 255; t[o + 2 * n + i] = px[i * 4 + 2] / 255; }
  });
  const out = await shapeSession.run({ [shapeSession.inputNames[0]]: new ort.Tensor('float32', t, [cells.length, 3, S, S]) });
  const d = out[shapeSession.outputNames[0]].data, k = shapeMetrics.classes.length;
  cells.forEach((b, j) => {
    let row = [...d.slice(j * k, j * k + k)];
    if (Math.abs(row.reduce((a, x) => a + x, 0) - 1) > 0.05) {   // logits: apply softmax
      const m = Math.max(...row), e = row.map((x) => Math.exp(x - m)), s = e.reduce((a, x) => a + x, 0);
      row = e.map((x) => x / s);
    }
    const best = row.indexOf(Math.max(...row));
    b.shape = shapeMetrics.classes[best]; b.sconf = row[best];
  });
}

function shapeSummary(list) {
  const counts = {}; let checked = 0;
  for (const f of list) for (const b of f.boxes) if (b.shape) { counts[b.shape] = (counts[b.shape] || 0) + 1; checked++; }
  const share = (names) => names.reduce((a, x) => a + (counts[x] || 0), 0) / (checked || 1);
  const flags = checked >= MIN_SHAPE_CELLS ? PATTERNS.filter(([, names, min]) => share(names) >= min).map(([id, names]) => ({ id, pct: 100 * share(names) })) : [];
  const abnormal = checked - (counts.normal || 0);
  return { counts, checked, abnormal, abnPct: checked ? (100 * abnormal) / checked : 0, flags,
    verdict: checked < MIN_SHAPE_CELLS ? 'few' : flags.length ? 'abn' : 'norm' };
}

// ---------- counting ----------
function summarise(boxes) {
  const count = (c) => boxes.filter((b) => b.cls === c).length;
  const infected = count('infected'), red = count('rbc') + infected, wbc = count('wbc');
  const strong = boxes.filter((b) => b.cls === 'infected' && b.conf >= POSITIVE_CONF).length;
  const unsure = boxes.filter((b) => b.cls === 'infected' && b.conf < UNSURE_CONF).length;
  const widths = boxes.filter((b) => b.cls === 'rbc').map((b) => b.x2 - b.x1).sort((a, b) => a - b);
  const cellPx = widths.length ? widths[widths.length >> 1] : 0;
  return { infected, red, wbc, strong, unsure, cellPx, lowRes: widths.length > 0 && cellPx < MIN_CELL_PX };
}
function combine(list) {
  const s = { infected: 0, red: 0, wbc: 0, strong: 0, unsure: 0, lowRes: false, fields: list.length };
  for (const f of list) { for (const k of ['infected', 'red', 'wbc', 'strong', 'unsure']) s[k] += f.sum[k]; s.lowRes ||= f.sum.lowRes; }
  s.parasitemia = s.red ? (100 * s.infected) / s.red : 0;
  s.verdict = s.strong ? 'pos' : s.infected ? 'poss' : 'neg';
  if (s.lowRes && s.verdict === 'pos') s.verdict = 'poss';
  return s;
}

// ---------- run ----------
const tick = () => new Promise((r) => setTimeout(r, 20));
function step(name) {
  const items = [...document.querySelectorAll('#progress li')], i = items.findIndex((l) => l.dataset.s === name);
  items.forEach((l, j) => { l.className = j < i ? 'done' : j === i ? 'now' : ''; });
}

async function run(list, exp) {
  if (!session) { alert('The AI model is not installed yet.'); return; }
  expert = exp; fields = []; cur = 0; mode = $('panel').value;
  if (mode !== 'malaria' && !shapeSession) { alert('The red-cell shape model is not installed yet.'); return; }
  if (!$('sampleId').value) newSampleId();
  $('result').hidden = true; $('progress').hidden = false;
  $('progress').scrollIntoView({ behavior: 'smooth', block: 'center' });
  for (const f of list) {
    step('prep'); await tick();
    const t0 = performance.now(), prep = toTensor(f.img);
    step('detect'); await tick();
    const boxes = $('thorough').checked ? await detectViews(f.img, prep) : await detect(f.img, prep);
    step('classify'); await tick();
    if (mode !== 'malaria') await classifyShapes(f.img, boxes);
    fields.push({ ...f, boxes, sum: summarise(boxes), ms: Math.round(performance.now() - t0) });
  }
  step('report'); await tick();
  slide = combine(fields);
  if (mode !== 'malaria') slide.shapes = shapeSummary(fields);
  $('progress').hidden = true; $('result').hidden = false; $('intro').hidden = true;
  render();
  $('result').scrollIntoView({ behavior: 'smooth' });
}

// ---------- drawing ----------
function draw() {
  const f = fields[cur], c = $('canvas'), g = c.getContext('2d');
  c.width = f.img.width; c.height = f.img.height;
  g.drawImage(f.img, 0, 0);
  const cut = $('compare').checked ? (c.width * $('split').value) / 100 : c.width;
  g.save(); g.beginPath(); g.rect(0, 0, cut, c.height); g.clip();
  const lw = Math.max(2, f.img.width / 500);
  for (const b of f.boxes) {
    const k = kind(b);
    if (k === 'rbc' && !$('showRbc').checked) continue;
    g.strokeStyle = COLORS[k]; g.lineWidth = k === 'rbc' ? lw : lw * 1.6;
    g.setLineDash(k === 'infected' && b.conf < UNSURE_CONF ? [lw * 3, lw * 2] : []);
    g.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
  }
  g.restore();
  if (cut < c.width) {
    g.fillStyle = '#fff'; g.fillRect(cut - lw / 2, 0, lw, c.height);
    g.font = `600 ${lw * 9}px Inter`; g.fillStyle = '#fff';
    g.fillText('AI marks', lw * 4, lw * 12); g.fillText('Original', cut + lw * 4, lw * 12);
  }
}

function zoomTo(b) {
  const f = fields[cur], z = $('zoomCanvas'), g = z.getContext('2d');
  const w = b.x2 - b.x1, h = b.y2 - b.y1, m = Math.max(w, h) * 0.8;
  g.clearRect(0, 0, 320, 320);
  g.drawImage(f.img, b.x1 - m / 2, b.y1 - m / 2, w + m, h + m, 0, 0, 320, 320);
  const k = kind(b), label = { infected: 'Infected red cell', rbc: 'Red cell', wbc: 'White blood cell', abn: 'Red cell' }[k];
  const sh = b.shape ? `<br>Shape: <b>${SHAPE_INFO[b.shape][0]}</b> (${(b.sconf * 100).toFixed(0)}%). ${SHAPE_INFO[b.shape][1]}` : '';
  $('zoomText').innerHTML = `<b>${label}</b>${k === 'infected' ? ` · AI confidence ${(b.conf * 100).toFixed(0)}%` : ''}${sh}` +
    (k === 'infected' && b.conf < UNSURE_CONF ? '<br><span class="hint">Uncertain: check this cell by eye.</span>' : '');
  $('zoom').showModal();
}
$('canvas').onclick = (e) => {
  const c = e.target, r = c.getBoundingClientRect();
  const x = ((e.clientX - r.left) * c.width) / r.width, y = ((e.clientY - r.top) * c.height) / r.height;
  const hit = fields[cur].boxes.filter((b) => x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2 && (kind(b) !== 'rbc' || $('showRbc').checked))
    .sort((a, b) => (a.x2 - a.x1) - (b.x2 - b.x1))[0];
  if (hit) zoomTo(hit);
};

// ---------- text ----------
const TEXT = {
  en: {
    pos: ['POSITIVE', 'Malaria parasites detected', 'Confirm by microscopy before treatment.'],
    poss: ['POSSIBLE', 'Possible malaria', 'Weak or uncertain detections. Re-check by eye or add more fields.'],
    neg: ['NEGATIVE', 'No parasites detected', 'In the fields examined. Check more fields if malaria is suspected.'],
    report: (s) => [
      `HemaScope examined ${s.fields} field${s.fields === 1 ? '' : 's'} and counted ${s.red} red cells, of which ${s.infected} look infected (parasitemia ${s.parasitemia.toFixed(2)}%). It also found ${s.wbc} white cell${s.wbc === 1 ? '' : 's'}.`,
      s.strong ? `${s.strong} infected cell${s.strong === 1 ? ' was' : 's were'} detected with good confidence.` : 'No infected cell reached the confidence needed for a positive result.',
      s.unsure ? `${s.unsure} detection${s.unsure === 1 ? ' is' : 's are'} uncertain (dashed boxes): check ${s.unsure === 1 ? 'it' : 'them'} by eye.` : '',
      s.lowRes ? 'At least one photo is low resolution. Retake it at full size; results may be unreliable.' : '',
      'Screening aid only, not a diagnosis. Trained on P. vivax lab images.',
    ],
  },
  ur: {
    pos: ['مثبت', 'ملیریا کے جراثیم ملے ہیں', 'علاج سے پہلے مائیکروسکوپ سے تصدیق کریں۔'],
    poss: ['ممکنہ', 'ملیریا کا امکان', 'نتائج کمزور یا غیر یقینی ہیں۔ آنکھ سے دوبارہ دیکھیں یا مزید تصاویر شامل کریں۔'],
    neg: ['منفی', 'کوئی جراثیم نہیں ملے', 'جانچے گئے حصوں میں۔ شک ہو تو سلائیڈ کے مزید حصے دیکھیں۔'],
    report: (s) => [
      `ہیما اسکوپ نے ${s.fields} تصویروں میں ${s.red} سرخ خلیے گنے، جن میں سے ${s.infected} متاثرہ لگتے ہیں (پیراسیٹیمیا ${s.parasitemia.toFixed(2)}٪)۔ ${s.wbc} سفید خلیے بھی ملے۔`,
      s.strong ? `${s.strong} متاثرہ خلیے اچھے اعتماد کے ساتھ ملے۔` : 'کوئی متاثرہ خلیہ مثبت نتیجے کے لیے کافی اعتماد تک نہیں پہنچا۔',
      s.unsure ? `${s.unsure} نشانات غیر یقینی ہیں (ٹوٹی لکیر والے خانے)، انہیں آنکھ سے دیکھیں۔` : '',
      s.lowRes ? 'کم از کم ایک تصویر کی ریزولوشن کم ہے۔ پوری سائز کی تصویر دوبارہ لیں۔' : '',
      'یہ صرف اسکریننگ ہے، تشخیص نہیں۔',
    ],
  },
};
const SHAPE_TEXT = {
  en: {
    abn: ['ABNORMAL', 'Abnormal red-cell shapes', 'A pattern linked to anaemia was found. Confirm with a blood count and a specialist.'],
    norm: ['NORMAL', 'Red-cell shapes look normal', 'No anaemia-related shape pattern in the fields examined.'],
    few: ['TOO FEW CELLS', 'Not enough cells to judge', `Fewer than ${MIN_SHAPE_CELLS} red cells were found. Add more fields.`],
    flags: {
      thal: ['Thalassaemia / iron-deficiency pattern', 'Many target, pale or small cells. Check haemoglobin, MCV and ferritin; consider Hb electrophoresis for thalassaemia.'],
      sphero: ['Spherocytes', 'Suggests hereditary spherocytosis or immune haemolysis. Check bilirubin, reticulocytes and a Coombs test.'],
      ellipto: ['Elliptocytes / ovalocytes', 'Seen in hereditary elliptocytosis and iron deficiency.'],
      schisto: ['Red-cell fragments', 'Can mean serious haemolysis (e.g. HUS, DIC). Needs urgent review.'],
      macro: ['Large cells', 'Suggests vitamin B12 or folate deficiency. Check MCV and B12/folate levels.'],
      tear: ['Teardrop cells', 'Can point to a bone-marrow problem. Refer for review.'],
    },
    report: (h) => [
      `The shape AI checked ${h.checked} red cells: ${h.abnormal} (${h.abnPct.toFixed(0)}%) do not look normal.`,
      h.flags.length ? `Flagged: ${h.flags.map((f) => `${SHAPE_TEXT.en.flags[f.id][0].toLowerCase()} (${f.pct.toFixed(0)}% of cells)`).join('; ')}.` : '',
      'Shape screening (beta) is trained on Chula RBC-12 smears; it cannot measure haemoglobin. Confirm with a full blood count.',
    ],
  },
  ur: {
    abn: ['غیر معمولی', 'سرخ خلیوں کی شکل غیر معمولی ہے', 'خون کی کمی سے جڑا نمونہ ملا ہے۔ خون کے ٹیسٹ اور ماہر سے تصدیق کریں۔'],
    norm: ['نارمل', 'سرخ خلیوں کی شکل نارمل ہے', 'جانچے گئے حصوں میں خون کی کمی والا کوئی نمونہ نہیں ملا۔'],
    few: ['خلیے کم ہیں', 'فیصلے کے لیے خلیے کافی نہیں', 'مزید تصاویر شامل کریں۔'],
    flags: {
      thal: ['تھیلیسیمیا / آئرن کی کمی کا نمونہ', 'بہت سے ٹارگٹ، پھیکے یا چھوٹے خلیے۔ ہیموگلوبن، MCV اور فیریٹن چیک کریں۔'],
      sphero: ['اسفیروسائٹس', 'موروثی اسفیروسائٹوسس یا خلیوں کے ٹوٹنے کی علامت۔'],
      ellipto: ['بیضوی خلیے', 'موروثی بیماری یا آئرن کی کمی میں ملتے ہیں۔'],
      schisto: ['ٹوٹے ہوئے خلیے', 'سنگین بیماری کی علامت ہو سکتی ہے۔ فوری معائنہ کریں۔'],
      macro: ['بڑے خلیے', 'وٹامن B12 یا فولیٹ کی کمی کی علامت۔'],
      tear: ['آنسو نما خلیے', 'ہڈی کے گودے کا مسئلہ ہو سکتا ہے۔'],
    },
    report: (h) => [
      `شکل والی AI نے ${h.checked} سرخ خلیے جانچے: ${h.abnormal} (${h.abnPct.toFixed(0)}٪) نارمل نہیں لگتے۔`,
      h.flags.length ? `نشاندہی: ${h.flags.map((f) => SHAPE_TEXT.ur.flags[f.id][0]).join('، ')}۔` : '',
      'یہ صرف اسکریننگ ہے۔ مکمل خون کے ٹیسٹ (CBC) سے تصدیق کریں۔',
    ],
  },
};
const VCLASS = { abn: 'abn', norm: 'neg', few: 'poss', pos: 'pos', poss: 'poss', neg: 'neg' };
const kpi = (k, v, d) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;

function render() {
  const s = slide, f = fields[cur], h = s.shapes, ST = SHAPE_TEXT[lang];
  const vk = mode === 'anaemia' ? h.verdict : s.verdict;
  const [lbl, title, note] = mode === 'anaemia' ? ST[vk] : TEXT[lang][vk];
  $('verdict').className = `verdict ${VCLASS[vk]}`;
  $('verdict').innerHTML = `<span class="lbl">${lbl}</span><b>${title}</b><small>${note}</small>` +
    (mode === 'both' ? `<small>Red-cell shapes: <b>${ST[h.verdict][0]}</b>. ${ST[h.verdict][1]}.</small>` : '');
  const exp = expert && mode !== 'anaemia' && expert.infected !== undefined ? ` <small>expert ${expert.infected}</small>` : '';
  const time = kpi('Analysis time', `${fields.reduce((a, x) => a + x.ms, 0)} ms`, 'On this device. No image was uploaded.');
  const main = h && h.flags.length ? ST.flags[h.flags[0].id][0] : '—';
  const shapeKpis = h ? kpi('Abnormal shapes', `${h.abnPct.toFixed(0)}%`, `${h.abnormal} of ${h.checked} red cells do not look normal.`) +
    kpi('Main finding', `<span class="vs">${main}</span>`, h.flags.length ? `${h.flags[0].pct.toFixed(0)}% of cells. Flag raised above a set share of cells.` : 'No shape pattern reached its flag level.') : '';
  $('kpis').innerHTML = mode === 'anaemia'
    ? kpi('Red cells checked', h.checked, `Across ${s.fields} field${s.fields === 1 ? '' : 's'}. Each cell is cut out and its shape named.`) + shapeKpis + time
    : kpi('Parasitemia', `${s.parasitemia.toFixed(2)}%`, 'Share of red cells that are infected. Used to judge how severe an infection is.') +
      kpi('Infected cells', `${s.infected}${exp}`, `${s.strong} confident, ${s.unsure} uncertain.`) +
      kpi('Red cells counted', s.red, `Across ${s.fields} field${s.fields === 1 ? '' : 's'}. More fields give a more reliable count.`) +
      (mode === 'both' ? shapeKpis : kpi('White cells', s.wbc, 'Counted for completeness; not used in the verdict.')) + time;
  $('infPanel').hidden = mode === 'anaemia';
  $('shapePanel').hidden = !h;
  if (h) {
    $('shapeFlags').innerHTML = h.flags.map((x) => `<div class="flag"><b>${ST.flags[x.id][0]}</b> · ${x.pct.toFixed(0)}% of cells<br>${ST.flags[x.id][1]}</div>`).join('');
    const exp2 = expert && mode === 'anaemia' ? expert : null;
    $('shapes').innerHTML = Object.entries(h.counts).sort((a, b) => b[1] - a[1]).map(([k, n]) =>
      `<div class="row ${k}"><span>${SHAPE_INFO[k][0]}</span><i style="width:${Math.max(2, (100 * n) / h.checked)}%"></i><span class="mono">${n} · ${((100 * n) / h.checked).toFixed(0)}%</span>` +
      `<span class="d">${SHAPE_INFO[k][1]}${exp2 ? ` Expert count: ${exp2[k] || 0}.` : ''}</span></div>`).join('') || '<p class="hint">No red cells found.</p>';
  }
  $('fieldNo').textContent = `${cur + 1} of ${fields.length} · ${f.name}`;
  $('fields').innerHTML = fields.length > 1 ? fields.map((x, i) =>
    `<button class="${i === cur ? 'on' : ''}" data-i="${i}">Field ${i + 1}: ${mode === 'anaemia' ? `${x.boxes.filter((b) => kind(b) === 'abn').length} abn.` : `${x.sum.infected} inf.`}</button>`).join('') : '';
  const inf = f.boxes.filter((b) => b.cls === 'infected').sort((a, b) => b.conf - a.conf);
  $('cellTable').innerHTML = inf.length
    ? '<tr><th>#</th><th>AI confidence</th><th>Status</th></tr>' + inf.map((b, i) =>
      `<tr class="click" data-i="${i}"><td class="mono">${i + 1}</td><td><span class="bar-c" style="width:${Math.round(b.conf * 80)}px"></span><span class="mono">${(b.conf * 100).toFixed(0)}%</span></td>` +
      `<td>${b.conf >= UNSURE_CONF ? 'Confident' : 'Check by eye'}</td></tr>`).join('')
    : '<tr><td class="hint">No infected cells in this field.</td></tr>';
  $('cellTable').querySelectorAll('tr.click').forEach((tr) => tr.onclick = () => zoomTo(inf[tr.dataset.i]));
  $('fields').querySelectorAll('button').forEach((b) => b.onclick = () => { cur = Number(b.dataset.i); render(); });
  $('report').dir = lang === 'ur' ? 'rtl' : 'ltr';
  $('report').innerHTML = reportLines(lang).map((p) => `<p>${p}</p>`).join('');
  draw();
  maybeTour('result');
}
function reportLines(l) {
  return [...(mode !== 'anaemia' ? TEXT[l].report(slide) : []), ...(slide.shapes ? SHAPE_TEXT[l].report(slide.shapes) : [])].filter(Boolean);
}

$('showRbc').onchange = draw;
$('compare').onchange = () => { $('split').hidden = !$('compare').checked; draw(); };
$('split').oninput = draw;
document.querySelectorAll('.seg button').forEach((b) => b.onclick = () => {
  lang = b.dataset.lang;
  document.querySelectorAll('.seg button').forEach((x) => x.classList.toggle('on', x === b));
  render();
});
$('new').onclick = () => {
  fields = []; $('result').hidden = true; $('intro').hidden = false; $('patient').value = ''; newSampleId();
  scrollTo({ top: 0, behavior: 'smooth' });
};

// ---------- worklist: PIN-locked, encrypted on the device ----------
// Records are encrypted with AES-256-GCM. The key is made from the PIN with PBKDF2 (250,000 rounds,
// random salt), so the PIN itself is never stored. A wrong PIN simply fails to decrypt.
const VAULT = 'hs-vault', ROUNDS = 250000, IDLE_MS = 10 * 60 * 1000;
let vaultKey = null, vaultSalt = null, records = null, idleTimer = 0, fails = 0, waitUntil = 0;
const enc = new TextEncoder(), dec = new TextDecoder();
const b64 = (buf) => btoa(String.fromCharCode(...new Uint8Array(buf)));
const unb64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);

async function deriveKey(pin, salt) {
  const base = await crypto.subtle.importKey('raw', enc.encode(pin), 'PBKDF2', false, ['deriveKey']);
  return crypto.subtle.deriveKey({ name: 'PBKDF2', salt, iterations: ROUNDS, hash: 'SHA-256' }, base,
    { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']);
}
async function seal(key, salt, list) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const data = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, enc.encode(JSON.stringify(list)));
  return { app: 'HemaScope', v: 1, rounds: ROUNDS, salt: b64(salt), iv: b64(iv), data: b64(data), count: list.length };
}
async function unseal(box, pin) {
  const key = await deriveKey(pin, unb64(box.salt));
  const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: unb64(box.iv) }, key, unb64(box.data));
  return { key, list: JSON.parse(dec.decode(plain)) };   // throws if the PIN is wrong
}
const vaultBox = () => JSON.parse(localStorage.getItem(VAULT) || 'null');
async function persist() {
  localStorage.setItem(VAULT, JSON.stringify(await seal(vaultKey, vaultSalt, records)));
  $('wlCount').textContent = records.length;
}
function lock() {
  vaultKey = records = null; clearTimeout(idleTimer);
  if (location.hash === '#worklist') renderWorklist();
}
function touch() { if (vaultKey) { clearTimeout(idleTimer); idleTimer = setTimeout(lock, IDLE_MS); } }
['pointerdown', 'keydown'].forEach((t) => addEventListener(t, touch, { passive: true }));

// The PIN dialog. kind: 'set' (new PIN, typed twice), 'unlock', or 'file' (PIN of a backup file).
function askPin(kind, check) {
  const d = $('pinDlg');
  const txt = {
    set: ['Set a PIN', 'Choose a 4 to 8 digit PIN. It protects patient records on this device. There is no way to recover it, so write it down somewhere safe.'],
    unlock: ['Enter your PIN', 'Saved records are locked.'],
    file: ['PIN for this backup', 'Enter the PIN that was in use when this backup was made.'],
  }[kind];
  $('pinTitle').textContent = txt[0]; $('pinText').textContent = txt[1];
  $('pin1').value = $('pin2').value = ''; $('pin1').placeholder = kind === 'set' ? 'New PIN' : 'PIN';
  $('pin2').hidden = kind !== 'set'; $('pinForgot').hidden = kind !== 'unlock'; $('pinErr').textContent = '';
  return new Promise((done) => {
    const finish = (v) => { d.close(); $('pinForm').onsubmit = $('pinCancel').onclick = $('pinForgot').onclick = null; done(v); };
    $('pinCancel').onclick = () => finish(null);
    $('pinForgot').onclick = () => {
      if (confirm('Reset the PIN? This permanently erases all saved records on this device (backups you downloaded are not affected).')) {
        localStorage.removeItem(VAULT); $('wlCount').textContent = 0; finish(null); ensureUnlocked();
      }
    };
    $('pinForm').onsubmit = async (e) => {
      e.preventDefault();
      const p = $('pin1').value;
      if (Date.now() < waitUntil) { $('pinErr').textContent = `Too many tries. Wait ${Math.ceil((waitUntil - Date.now()) / 1000)} s.`; return; }
      if (!/^\d{4,8}$/.test(p)) { $('pinErr').textContent = 'Use 4 to 8 digits.'; return; }
      if (kind === 'set' && p !== $('pin2').value) { $('pinErr').textContent = 'The two PINs do not match.'; return; }
      $('pinOk').disabled = true; $('pinErr').textContent = 'Checking…';
      try { const r = await check(p); fails = 0; finish(r); }
      catch {
        fails++; if (fails >= 5) { waitUntil = Date.now() + 30000; fails = 0; }
        $('pinErr').textContent = 'Wrong PIN.'; $('pin1').value = ''; $('pin1').focus();
      } finally { $('pinOk').disabled = false; }
    };
    d.showModal(); $('pin1').focus();
  });
}

// Makes sure records are open: sets a PIN the first time, otherwise asks for it.
async function ensureUnlocked() {
  if (vaultKey) { touch(); return true; }
  const box = vaultBox();
  const ok = await askPin(box ? 'unlock' : 'set', async (pin) => {
    if (box) { const r = await unseal(box, pin); vaultSalt = unb64(box.salt); vaultKey = r.key; records = r.list; }
    else {
      vaultSalt = crypto.getRandomValues(new Uint8Array(16)); vaultKey = await deriveKey(pin, vaultSalt);
      records = JSON.parse(localStorage.getItem('hs-history') || '[]');   // move any older, unencrypted records in
      await persist(); localStorage.removeItem('hs-history');
    }
    return true;
  });
  if (ok) touch();
  if (location.hash === '#worklist') renderWorklist();
  return !!ok;
}

$('save').onclick = async () => {
  if (!(await ensureUnlocked())) return;
  records.unshift({ id: $('sampleId').value, patient: $('patient').value.trim() || '—', date: new Date().toISOString(),
    fields: slide.fields, red: slide.red, infected: slide.infected, parasitemia: slide.parasitemia, verdict: slide.verdict, mode,
    shape: slide.shapes ? slide.shapes.verdict : null, abnPct: slide.shapes ? slide.shapes.abnPct : 0 });
  await persist();
  $('save').textContent = 'Saved ✓'; setTimeout(() => $('save').textContent = 'Save to worklist', 1500);
  newSampleId();
};
$('lockBtn').onclick = lock;

function renderWorklist() {
  // Backup tools are always visible; each one asks for the PIN (or to set one) when needed.
  const box = vaultBox();
  $('wlTools').hidden = false; $('lockBtn').hidden = !vaultKey; $('exportBk').hidden = !box;
  if (!vaultKey) {
    $('wl').innerHTML = box
      ? `<tr><td class="locked">🔒 ${box.count} saved record${box.count === 1 ? ' is' : 's are'} locked. <button class="btn primary" id="unlockBtn">Unlock with PIN</button></td></tr>`
      : '<tr><td class="locked">No PIN yet. Set one now to protect saved results, or it will be asked the first time you save. <button class="btn primary" id="unlockBtn">Set a PIN</button></td></tr>';
    $('unlockBtn').onclick = ensureUnlocked;
    return;
  }
  const list = records;
  if (!list.length) { $('wl').innerHTML = '<tr><td class="hint">No saved analyses yet. Run an analysis and press "Save to worklist".</td></tr>'; return; }
  $('wl').innerHTML = '<tr><th>Date</th><th>Sample</th><th>Patient</th><th>Result</th><th>Parasitemia</th><th>Trend</th><th></th></tr>' +
    list.map((r, i) => {
      const mal = r.mode !== 'anaemia';
      const prev = mal && list.slice(i + 1).find((p) => p.patient === r.patient && r.patient !== '—' && p.mode !== 'anaemia');
      const trend = !prev ? '' : r.parasitemia > prev.parasitemia ? '↑ rising' : r.parasitemia < prev.parasitemia ? '↓ falling' : '→ same';
      const chips = (mal && TEXT.en[r.verdict] ? `<span class="chip ${r.verdict}">Malaria ${TEXT.en[r.verdict][0]}</span> ` : '') +
        (SHAPE_TEXT.en[r.shape] ? `<span class="chip ${r.shape === 'norm' ? 'norm' : 'abn'}">Shapes ${SHAPE_TEXT.en[r.shape][0]}</span>` : '');
      return `<tr><td class="mono">${esc(String(r.date).slice(0, 16).replace('T', ' '))}</td><td class="mono">${esc(r.id)}</td><td>${esc(r.patient)}</td>` +
        `<td>${chips}</td><td class="mono">${mal ? `${(+r.parasitemia).toFixed(2)}% <span class="hint">(${+r.infected}/${+r.red})</span>` : `— <span class="hint">(${(+r.abnPct).toFixed(0)}% abnormal shapes)</span>`}</td>` +
        `<td>${trend}</td><td><button class="btn ghost" data-del="${i}">Delete</button></td></tr>`;
    }).join('');
  $('wl').querySelectorAll('[data-del]').forEach((b) => b.onclick = async () => {
    const r = records[Number(b.dataset.del)];
    if (!confirm(`Delete sample ${r.id}? This cannot be undone.`)) return;
    records.splice(Number(b.dataset.del), 1); await persist(); renderWorklist();
  });
}

// ---------- backup ----------
$('exportBk').onclick = async () => {
  if (!(await ensureUnlocked())) return;
  const box = await seal(vaultKey, vaultSalt, records);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(box)], { type: 'application/json' }));
  a.download = `hemascope-backup-${new Date().toISOString().slice(0, 10)}.hsbackup`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
$('importBk').onchange = async (e) => {
  const file = e.target.files[0]; e.target.value = '';
  if (!file || !(await ensureUnlocked())) return;
  let box;
  try { box = JSON.parse(await file.text()); if (box.app !== 'HemaScope') throw 0; }
  catch { alert('This is not a HemaScope backup file.'); return; }
  const list = await askPin('file', async (pin) => (await unseal(box, pin)).list);
  if (!list) return;
  const have = new Set(records.map((r) => `${r.id}|${r.date}`));
  const add = list.filter((r) => r && r.id && r.date && !have.has(`${r.id}|${r.date}`));
  records = [...records, ...add].sort((a, b) => (a.date < b.date ? 1 : -1));
  await persist(); renderWorklist();
  alert(`Restored ${add.length} record${add.length === 1 ? '' : 's'}${list.length > add.length ? ` (${list.length - add.length} already here)` : ''}.`);
};

// ---------- PDF (print) ----------
$('print').onclick = () => {
  const s = slide, h = s.shapes, [lbl, title] = mode === 'anaemia' ? SHAPE_TEXT.en[h.verdict] : TEXT.en[s.verdict];
  const test = { malaria: 'Malaria screening', anaemia: 'Red-cell shape (anaemia) screening', both: 'Malaria and red-cell shape screening' }[mode];
  const shapeRows = h ? `<tr><td>Cells shape-checked</td><td>${h.checked}</td><td>Abnormal shapes</td><td>${h.abnPct.toFixed(0)}%</td></tr>
    <tr><td>Shapes</td><td colspan="3">${Object.entries(h.counts).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${SHAPE_INFO[k][0]}: ${n}`).join(', ')}</td></tr>` : '';
  $('printout').innerHTML = `<h2>HemaScope · ${test} report</h2>
    <table><tr><td>Sample ID</td><td>${$('sampleId').value}</td><td>Patient ID</td><td>${$('patient').value || '—'}</td></tr>
    <tr><td>Date</td><td>${new Date().toLocaleString()}</td><td>Fields examined</td><td>${s.fields}</td></tr></table>
    <h3>Result: ${lbl}, ${title}</h3>
    <table><tr><td>Red cells</td><td>${s.red}</td><td>Infected</td><td>${s.infected}</td></tr>
    <tr><td>Parasitemia</td><td>${mode === 'anaemia' ? 'n/a' : `${s.parasitemia.toFixed(2)}%`}</td><td>White cells</td><td>${s.wbc}</td></tr>${shapeRows}</table>
    ${reportLines(lang).map((p) => `<p dir="${lang === 'ur' ? 'rtl' : 'ltr'}">${p}</p>`).join('')}
    <img src="${$('canvas').toDataURL('image/jpeg', 0.85)}" alt="Annotated field">
    <p><i>Generated on-device by HemaScope (${metrics ? metrics.model : 'YOLO'}). Screening aid only; confirm by microscopy.</i></p>`;
  print();
};

// ---------- performance page ----------
function showMetrics(m) {
  $('perfSrc').textContent = `${m.model} object detector · ${m.test_images} held-out test images from ${m.dataset}. ` +
    `Malaria-free slides are rare in this dataset: ${m.clean_false_alarms} of ${m.slides_clean} were wrongly flagged, too few to judge.`;
  $('homeStats').insertAdjacentHTML('afterbegin',
    stat(`${Math.round((100 * m.slides_caught) / m.slides_infected)}%`, 'of malaria slides caught', `${m.slides_caught} of ${m.slides_infected} infected test slides were called positive.`) +
    stat(`${m.infected_precision}%`, 'of infected-cell marks correct', 'When it boxes a cell as infected, this is how often it is right.') +
    stat(`${m.ap50.rbc}%`, 'red-cell detection', 'How well it finds and outlines red cells (AP50).'));
  $('metrics').innerHTML =
    stat(`${m.slides_caught}/${m.slides_infected}`, 'malaria slides caught', `${Math.round((100 * m.slides_caught) / m.slides_infected)}% of infected test slides were called positive.`) +
    stat(`${m.infected_precision}%`, 'marks correct (precision)', 'Of cells boxed as infected, this many really were.') +
    stat(`${m.infected_recall}%`, 'infected cells found (recall)', 'Of all infected cells, this many were boxed.') +
    stat(`${m.ap50.rbc}%`, 'red-cell detection', 'AP50: how well it finds and outlines red cells.');
}
function showShapeMetrics(m) {
  const total = Object.values(m.per_class).reduce((a, x) => a + x.total, 0);
  $('shapeSrc').textContent = `${m.model} classifier · ${m.overall_accuracy}% of ${total} held-out test cells named correctly (${m.dataset}).`;
  $('shapeMetrics').innerHTML = '<tr><th>Shape</th><th>Named correctly</th><th class="num">Test cells</th></tr>' +
    Object.entries(m.per_class).sort((a, b) => b[1].accuracy - a[1].accuracy).map(([k, x]) =>
      `<tr><td><b>${SHAPE_INFO[k][0]}</b><small>${SHAPE_INFO[k][1]}</small></td>` +
      `<td><span class="track"><i class="${x.accuracy < 60 ? 'weak' : ''}" style="width:${x.accuracy}%"></i></span><span class="mono">${x.accuracy}%</span>${x.accuracy < 60 ? ' <span class="chip poss">weak</span>' : ''}</td>` +
      `<td class="num mono">${x.correct} / ${x.total}</td></tr>`).join('');
  $('homeStats').insertAdjacentHTML('beforeend', stat(`${m.overall_accuracy}%`, 'of cell shapes named correctly', `Anaemia test: ${total} test cells across 12 shapes.`));
}

// ---------- onboarding tour ----------
// Two short tours, each shown once: "intake" when someone first opens the app, "result" on their first result.
// Each step highlights one part of the screen and explains it in plain words.
const TOURS = {
  intake: [
    { el: null, title: 'Welcome to HemaScope', text: 'This 30-second tour shows how to check a blood smear for malaria and anaemia. You can skip it at any time.' },
    { el: '#panel', title: '1. Choose the test', text: 'Malaria finds infected red cells. Anaemia & thalassaemia looks at the shape of every red cell. "Both tests" does both from the same photo.' },
    { el: '#drop', title: '2. Add smear photos', text: 'Drop or pick photos taken through the microscope, or use the camera. Several photos of one slide give one combined result.' },
    { el: '#gallery', title: '3. No slide? Try a reference slide', text: 'These are real test images counted by experts. Each card shows whether the AI agreed with the expert, including the slides it gets wrong.' },
    { el: '.nav a[href="#worklist"]', title: '4. Save and follow patients', text: 'Results you save go to the Worklist, locked with a PIN and encrypted on this device. Nothing is uploaded.' },
    { el: null, title: 'Ready', text: 'Try a reference slide now to see a full result.', done: 'Try slide REF-1', act: () => document.querySelector('#gallery .slide')?.click() },
  ],
  result: [
    { el: '#verdict', title: 'The verdict', text: 'Positive, possible or negative. "Possible" means the AI saw something weak: a person should look.' },
    { el: '#kpis', title: 'The numbers', text: 'Parasitemia is the share of red cells infected. Each card says what its number means.' },
    { el: '#canvas', title: 'See what the AI saw', text: 'Every finding is boxed. Dashed boxes are uncertain. Click any box for a close-up, or turn on "Before / after".' },
    { el: '.seg', title: 'Report in English or Urdu', text: 'The written report switches language here, and "Export PDF" prints it.' },
    { el: '#save', title: 'Save it', text: 'Saves the result to the Worklist. The first time, you will set a PIN.' },
  ],
};
let tourRun = null;

function maybeTour(name) {
  if (localStorage.getItem(`hs-tour-${name}`) || tourRun || !$('home').hidden) return;
  setTimeout(() => startTour(name), name === 'result' ? 900 : 500);
}
function startTour(name) {
  if (tourRun) return;
  localStorage.setItem(`hs-tour-${name}`, '1');
  tourRun = { steps: TOURS[name], i: 0 };
  $('tour').hidden = false;
  showStep();
}
function endTour() {
  $('tour').hidden = true; tourRun = null;
}
async function showStep() {
  const { steps, i } = tourRun, s = steps[i], el = s.el && document.querySelector(s.el);
  const visible = el && el.getClientRects().length;
  $('tourStep').textContent = `${i + 1} of ${steps.length}`;
  $('tourTitle').textContent = s.title; $('tourText').textContent = s.text;
  $('tourBack').hidden = i === 0;
  $('tourNext').textContent = s.done || (i === steps.length - 1 ? 'Done' : 'Next');
  $('tour').classList.toggle('center', !visible);
  if (visible) {
    el.scrollIntoView({ block: 'center', behavior: 'smooth' });
    await new Promise((r) => setTimeout(r, 380));
  }
  placeTour();
  $('tourNext').focus();
}
function placeTour() {
  if (!tourRun) return;
  const s = tourRun.steps[tourRun.i], el = s.el && document.querySelector(s.el), spot = $('tourSpot'), card = $('tourCard');
  if (!el || !el.getClientRects().length) { spot.style.cssText = 'opacity:0'; card.style.cssText = ''; return; }
  const r = el.getBoundingClientRect(), pad = 6;
  spot.style.cssText = `opacity:1;left:${r.left - pad}px;top:${r.top - pad}px;width:${r.width + pad * 2}px;height:${r.height + pad * 2}px`;
  if (innerWidth < 600) { card.style.cssText = ''; return; }          // phones: card sits at the bottom (CSS)
  const w = card.offsetWidth, h = card.offsetHeight, gap = 14;
  const below = r.bottom + gap + h < innerHeight, above = r.top - gap - h > 0;
  let top = below ? r.bottom + gap : above ? r.top - gap - h : Math.max(12, innerHeight - h - 12);
  let left = Math.min(Math.max(12, r.left), innerWidth - w - 12);
  if (!below && !above && r.right + gap + w < innerWidth) { left = r.right + gap; top = Math.min(Math.max(12, r.top), innerHeight - h - 12); }
  card.style.cssText = `left:${left}px;top:${top}px`;
}
$('tourNext').onclick = () => {
  const s = tourRun.steps[tourRun.i];
  if (tourRun.i < tourRun.steps.length - 1) { tourRun.i++; showStep(); return; }
  endTour(); if (s.act) s.act();
};
$('tourBack').onclick = () => { if (tourRun.i > 0) { tourRun.i--; showStep(); } };
$('tourSkip').onclick = endTour;
addEventListener('keydown', (e) => { if (tourRun && e.key === 'Escape') endTour(); });
addEventListener('resize', placeTour);
addEventListener('scroll', placeTour, { passive: true, capture: true });
document.querySelectorAll('.tourAgain').forEach((b) => b.onclick = () => {
  localStorage.removeItem('hs-tour-intake'); localStorage.removeItem('hs-tour-result');
  if (location.hash !== '#analyse') location.hash = 'analyse';
  $('new').click(); setTimeout(() => startTour('intake'), 400);
});

// ---------- batch analysis: many samples in one go, one photo = one sample ----------
let batch = [];
async function analyseOne(f) {
  const t0 = performance.now(), prep = toTensor(f.img);
  const boxes = $('bThorough').checked ? await detectViews(f.img, prep) : await detect(f.img, prep);
  if (mode !== 'malaria') await classifyShapes(f.img, boxes);
  const field = { ...f, boxes, sum: summarise(boxes), ms: Math.round(performance.now() - t0) };
  const s = combine([field]); if (mode !== 'malaria') s.shapes = shapeSummary([field]);
  return { field, s, mode };
}
function batchCell(r) {
  const { s } = r, mal = r.mode !== 'anaemia';
  const chips = (mal ? `<span class="chip ${s.verdict}">${TEXT.en[s.verdict][0]}</span> ` : '') +
    (s.shapes ? `<span class="chip ${s.shapes.verdict === 'norm' ? 'norm' : 'abn'}">${SHAPE_TEXT.en[s.shapes.verdict][0]}</span>` : '');
  const num = mal ? `${s.parasitemia.toFixed(2)}% <span class="hint">(${s.infected}/${s.red})</span>` : `${s.shapes.abnPct.toFixed(0)}% abnormal`;
  return `<td>${chips}</td><td class="mono">${num}</td><td class="mono">${r.field.ms} ms</td>`;
}
function renderBatch() {
  const done = batch.filter((r) => r.s).length, pos = batch.filter((r) => r.s && (r.s.verdict !== 'neg' && r.mode !== 'anaemia' || r.s.shapes && r.s.shapes.verdict === 'abn')).length;
  $('bSummary').innerHTML = batch.length ? `<b>${done} of ${batch.length}</b> analysed · <b class="${pos ? 'red' : ''}">${pos}</b> need review` : '';
  $('bTools').hidden = !done || done < batch.length;
  $('bTable').innerHTML = batch.length ? '<tr><th>#</th><th>Sample (file)</th><th>Result</th><th>Finding</th><th>Time</th></tr>' +
    batch.map((r, i) => `<tr class="${r.s ? 'click' : ''}" data-i="${i}"><td class="mono">${i + 1}</td><td>${esc(r.name)}</td>` +
      (r.s ? batchCell(r) : `<td colspan="3" class="hint">${r.err || (i === batch.running ? 'Analysing…' : 'Waiting')}</td>`) + '</tr>').join('') : '';
  $('bTable').querySelectorAll('tr.click').forEach((tr) => tr.onclick = () => openBatch(batch[tr.dataset.i]));
}
async function runBatch(files) {
  if (!session) { alert('The AI model is not installed yet.'); return; }
  mode = $('bPanel').value;
  if (mode !== 'malaria' && !shapeSession) { alert('The red-cell shape model is not installed yet.'); return; }
  batch = [...files].filter((f) => f.type.startsWith('image/')).map((f) => ({ file: f, name: f.name.replace(/\.[^.]+$/, '') }));
  for (let i = 0; i < batch.length; i++) {
    batch.running = i; renderBatch(); await tick();
    try { Object.assign(batch[i], await analyseOne({ img: await loadImage(URL.createObjectURL(batch[i].file)), name: batch[i].name })); }
    catch { batch[i].err = 'Could not read this image'; }
  }
  batch.running = -1; renderBatch();
}
function openBatch(r) {           // show one batch sample as a full result on the analysis page
  mode = r.mode; fields = [r.field]; cur = 0; slide = r.s; expert = null;
  $('patient').value = r.name; $('panel').value = r.mode;
  location.hash = 'analyse';
  setTimeout(() => { $('intro').hidden = true; $('progress').hidden = true; $('result').hidden = false; render(); $('result').scrollIntoView(); }, 50);
}
$('bFile').onchange = (e) => { runBatch(e.target.files); e.target.value = ''; };
const bDrop = $('bDrop');
bDrop.ondragover = (e) => { e.preventDefault(); bDrop.classList.add('over'); };
bDrop.ondragleave = () => bDrop.classList.remove('over');
bDrop.ondrop = (e) => { e.preventDefault(); bDrop.classList.remove('over'); runBatch(e.dataTransfer.files); };
$('bSave').onclick = async () => {
  if (!(await ensureUnlocked())) return;
  for (const r of batch.filter((x) => x.s)) {
    newSampleId();
    records.unshift({ id: $('sampleId').value, patient: r.name, date: new Date().toISOString(), fields: 1, red: r.s.red, infected: r.s.infected,
      parasitemia: r.s.parasitemia, verdict: r.s.verdict, mode: r.mode, shape: r.s.shapes ? r.s.shapes.verdict : null, abnPct: r.s.shapes ? r.s.shapes.abnPct : 0 });
  }
  await persist(); newSampleId();
  $('bSave').textContent = `Saved ${batch.filter((x) => x.s).length} ✓`; setTimeout(() => $('bSave').textContent = 'Save all to worklist', 2000);
};
$('bCsv').onclick = () => {
  const q = (v) => `"${String(v).replace(/"/g, '""')}"`;
  const rows = [['sample', 'test', 'malaria_result', 'red_cells', 'infected', 'parasitemia_pct', 'shape_result', 'abnormal_shapes_pct', 'ms']].concat(
    batch.filter((r) => r.s).map((r) => [r.name, r.mode, r.mode === 'anaemia' ? '' : TEXT.en[r.s.verdict][0], r.s.red, r.s.infected, r.s.parasitemia.toFixed(2),
      r.s.shapes ? SHAPE_TEXT.en[r.s.shapes.verdict][0] : '', r.s.shapes ? r.s.shapes.abnPct.toFixed(1) : '', r.field.ms]));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.map((r) => r.map(q).join(',')).join('\n')], { type: 'text/csv' }));
  a.download = `hemascope-batch-${new Date().toISOString().slice(0, 10)}.csv`; a.click();
};

// ---------- live microscope camera ----------
// A microscope camera that plugs in by USB (or HDMI through a USB capture card) appears to the browser as a webcam.
let stream = null, shots = [];
async function startScope(deviceId) {
  stopScope();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 3840 }, height: { ideal: 2160 } } : { width: { ideal: 3840 }, height: { ideal: 2160 } } });
  } catch (e) { $('scopeMsg').textContent = e.name === 'NotAllowedError' ? 'Camera permission was refused. Allow it in the browser\'s address bar and try again.' : 'No camera found. Plug in the microscope camera by USB and try again.'; return; }
  $('live').srcObject = stream; $('scopeLive').hidden = false; $('scopeMsg').textContent = '';
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  const now = stream.getVideoTracks()[0].getSettings();
  $('camSel').innerHTML = cams.map((c, i) => `<option value="${c.deviceId}" ${c.deviceId === now.deviceId ? 'selected' : ''}>${esc(c.label || `Camera ${i + 1}`)}</option>`).join('');
  $('camRes').textContent = `${now.width}×${now.height}`;
}
function stopScope() { if (stream) stream.getTracks().forEach((t) => t.stop()); stream = null; $('scopeLive').hidden = true; }
function renderShots() {
  $('shots').innerHTML = shots.map((s, i) => `<button class="shot" data-i="${i}" title="Remove this field"><img src="${s.img.src}" alt="Field ${i + 1}"><span>Field ${i + 1} ✕</span></button>`).join('');
  $('shots').querySelectorAll('.shot').forEach((b) => b.onclick = () => { shots.splice(Number(b.dataset.i), 1); renderShots(); });
  $('snapGo').disabled = !shots.length; $('snapGo').textContent = `Analyse ${shots.length} field${shots.length === 1 ? '' : 's'}`;
}
$('scopeBtn').onclick = () => { $('scope').hidden = false; startScope(); $('scope').scrollIntoView({ behavior: 'smooth', block: 'center' }); };
$('camSel').onchange = () => startScope($('camSel').value);
$('scopeStop').onclick = () => { stopScope(); $('scope').hidden = true; };
$('snap').onclick = async () => {
  const v = $('live'), c = document.createElement('canvas'); c.width = v.videoWidth; c.height = v.videoHeight;
  c.getContext('2d').drawImage(v, 0, 0);
  shots.push({ img: await loadImage(c.toDataURL('image/jpeg', 0.92)), name: `Live field ${shots.length + 1}` });
  $('live').classList.add('flash'); setTimeout(() => $('live').classList.remove('flash'), 150);
  renderShots();
};
$('snapGo').onclick = () => { const list = shots; shots = []; renderShots(); run(list, null); };

// ---------- start ----------
$('today').textContent = new Date().toDateString();
$('wlCount').textContent = vaultBox() ? vaultBox().count : JSON.parse(localStorage.getItem('hs-history') || '[]').length;
setNet(); route(); newSampleId();
loadExtras().then(loadModel);
