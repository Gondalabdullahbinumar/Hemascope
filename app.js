// HemaScope: on-device malaria screening. A YOLO detector runs in the browser with onnxruntime-web.
'use strict';

const SIZE = 1024;                       // the model's input is SIZE x SIZE
const NAMES = ['rbc', 'wbc', 'infected'];
const MIN_CONF = [0.25, 0.25, 0.05];     // lowest confidence kept, per class (infected = screening threshold)
const POSITIVE_CONF = 0.25;              // an infected cell at or above this makes the sample POSITIVE
const UNSURE_CONF = 0.40;                // infected cells below this are "uncertain, check by eye"
const MIN_CELL_PX = 50;                  // red cells narrower than this in the photo = low resolution
const COLORS = { rbc: '#14b8a6', wbc: '#6366f1', infected: '#ef4444' };

const $ = (id) => document.getElementById(id);
let session = null, lang = 'en', fields = [], cur = 0, slide = null, expert = null, metrics = null;

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js').catch(() => {});

// ---------- shell: pages, network, ids ----------
const PAGES = { analyse: 'New analysis', worklist: 'Worklist', performance: 'Model performance', about: 'About' };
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
}
addEventListener('hashchange', route);
document.querySelectorAll('.enter').forEach((b) => b.onclick = () => {
  localStorage.setItem('hs-entered', '1');
  if (location.hash === '#analyse') route(); else location.hash = 'analyse';
});
document.querySelector('a[href="#home-how"]').onclick = (e) => { e.preventDefault(); $('home-how').scrollIntoView({ behavior: 'smooth' }); };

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
}

async function loadExtras() {
  try {
    metrics = await (await fetch('model/metrics.json')).json();
    showMetrics(metrics);
  } catch {}
  try {
    const samples = await (await fetch('model/samples/samples.json')).json();
    $('gallery').innerHTML = '';
    samples.forEach((s, i) => {
      const b = document.createElement('button');
      b.className = 'slide';
      b.innerHTML = `<img src="model/samples/${s.file}" alt="Reference slide ${i + 1}" loading="lazy">
        <span>REF-${i + 1} · expert: ${s.expert.infected ? `${s.expert.infected} infected` : 'no parasites'}</span>`;
      b.onclick = async () => run([{ img: await loadImage(`model/samples/${s.file}`), name: `REF-${i + 1}` }], s.expert);
      $('gallery').appendChild(b);
    });
  } catch { $('gallery').innerHTML = '<p class="hint">Reference slides appear once the model is installed.</p>'; }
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
  expert = exp; fields = []; cur = 0;
  if (!$('sampleId').value) newSampleId();
  $('result').hidden = true; $('progress').hidden = false;
  $('progress').scrollIntoView({ behavior: 'smooth', block: 'center' });
  for (const f of list) {
    step('prep'); await tick();
    const t0 = performance.now(), prep = toTensor(f.img);
    step('detect'); await tick();
    const boxes = await detect(f.img, prep);
    step('classify'); await tick();
    fields.push({ ...f, boxes, sum: summarise(boxes), ms: Math.round(performance.now() - t0) });
  }
  step('report'); await tick();
  slide = combine(fields);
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
    if (b.cls === 'rbc' && !$('showRbc').checked) continue;
    g.strokeStyle = COLORS[b.cls]; g.lineWidth = b.cls === 'infected' ? lw * 1.6 : lw;
    g.setLineDash(b.cls === 'infected' && b.conf < UNSURE_CONF ? [lw * 3, lw * 2] : []);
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
  const label = { infected: 'Infected red cell', rbc: 'Healthy red cell', wbc: 'White blood cell' }[b.cls];
  $('zoomText').innerHTML = `<b>${label}</b> · AI confidence ${(b.conf * 100).toFixed(0)}%` +
    (b.cls === 'infected' && b.conf < UNSURE_CONF ? '<br><span class="hint">Uncertain: check this cell by eye.</span>' : '');
  $('zoom').showModal();
}
$('canvas').onclick = (e) => {
  const c = e.target, r = c.getBoundingClientRect();
  const x = ((e.clientX - r.left) * c.width) / r.width, y = ((e.clientY - r.top) * c.height) / r.height;
  const hit = fields[cur].boxes.filter((b) => x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2 && (b.cls !== 'rbc' || $('showRbc').checked))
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
const kpi = (k, v, d) => `<div class="kpi"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`;

function render() {
  const s = slide, f = fields[cur], [lbl, title, note] = TEXT[lang][s.verdict];
  $('verdict').className = `verdict ${s.verdict}`;
  $('verdict').innerHTML = `<span class="lbl">${lbl}</span><b>${title}</b><small>${note}</small>`;
  const exp = expert ? ` <small>expert ${expert.infected}</small>` : '';
  $('kpis').innerHTML =
    kpi('Parasitemia', `${s.parasitemia.toFixed(2)}%`, 'Share of red cells that are infected. Used to judge how severe an infection is.') +
    kpi('Infected cells', `${s.infected}${exp}`, `${s.strong} confident, ${s.unsure} uncertain.`) +
    kpi('Red cells counted', s.red, `Across ${s.fields} field${s.fields === 1 ? '' : 's'}. More fields give a more reliable count.`) +
    kpi('White cells', s.wbc, 'Counted for completeness; not used in the verdict.') +
    kpi('Analysis time', `${fields.reduce((a, x) => a + x.ms, 0)} ms`, 'On this device. No image was uploaded.');
  $('fieldNo').textContent = `${cur + 1} of ${fields.length} · ${f.name}`;
  $('fields').innerHTML = fields.length > 1 ? fields.map((x, i) =>
    `<button class="${i === cur ? 'on' : ''}" data-i="${i}">Field ${i + 1}: ${x.sum.infected} inf.</button>`).join('') : '';
  const inf = f.boxes.filter((b) => b.cls === 'infected').sort((a, b) => b.conf - a.conf);
  $('cellTable').innerHTML = inf.length
    ? '<tr><th>#</th><th>AI confidence</th><th>Status</th></tr>' + inf.map((b, i) =>
      `<tr class="click" data-i="${i}"><td class="mono">${i + 1}</td><td><span class="bar-c" style="width:${Math.round(b.conf * 80)}px"></span><span class="mono">${(b.conf * 100).toFixed(0)}%</span></td>` +
      `<td>${b.conf >= UNSURE_CONF ? 'Confident' : 'Check by eye'}</td></tr>`).join('')
    : '<tr><td class="hint">No infected cells in this field.</td></tr>';
  $('cellTable').querySelectorAll('tr.click').forEach((tr) => tr.onclick = () => zoomTo(inf[tr.dataset.i]));
  $('fields').querySelectorAll('button').forEach((b) => b.onclick = () => { cur = Number(b.dataset.i); render(); });
  $('report').dir = lang === 'ur' ? 'rtl' : 'ltr';
  $('report').innerHTML = TEXT[lang].report(s).filter(Boolean).map((p) => `<p>${p}</p>`).join('');
  draw();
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

// ---------- worklist ----------
const getHistory = () => JSON.parse(localStorage.getItem('hs-history') || '[]');
function saveHistory(list) { localStorage.setItem('hs-history', JSON.stringify(list)); $('wlCount').textContent = list.length; }
$('save').onclick = () => {
  const list = getHistory();
  list.unshift({ id: $('sampleId').value, patient: $('patient').value.trim() || '—', date: new Date().toISOString(),
    fields: slide.fields, red: slide.red, infected: slide.infected, parasitemia: slide.parasitemia, verdict: slide.verdict });
  saveHistory(list);
  $('save').textContent = 'Saved ✓'; setTimeout(() => $('save').textContent = 'Save to worklist', 1500);
  newSampleId();
};
function renderWorklist() {
  const list = getHistory();
  if (!list.length) { $('wl').innerHTML = '<tr><td class="hint">No saved analyses yet. Run an analysis and press "Save to worklist".</td></tr>'; return; }
  $('wl').innerHTML = '<tr><th>Date</th><th>Sample</th><th>Patient</th><th>Result</th><th>Parasitemia</th><th>Trend</th><th></th></tr>' +
    list.map((r, i) => {
      const prev = list.slice(i + 1).find((p) => p.patient === r.patient && r.patient !== '—');
      const trend = !prev ? '' : r.parasitemia > prev.parasitemia ? '↑ rising' : r.parasitemia < prev.parasitemia ? '↓ falling' : '→ same';
      return `<tr><td class="mono">${r.date.slice(0, 16).replace('T', ' ')}</td><td class="mono">${r.id}</td><td>${r.patient}</td>` +
        `<td><span class="chip ${r.verdict}">${TEXT.en[r.verdict][0]}</span></td><td class="mono">${r.parasitemia.toFixed(2)}% <span class="hint">(${r.infected}/${r.red})</span></td>` +
        `<td>${trend}</td><td><button class="btn ghost" data-del="${i}">Delete</button></td></tr>`;
    }).join('');
  $('wl').querySelectorAll('[data-del]').forEach((b) => b.onclick = () => {
    const l = getHistory(); l.splice(Number(b.dataset.del), 1); saveHistory(l); renderWorklist();
  });
}

// ---------- PDF (print) ----------
$('print').onclick = () => {
  const s = slide, [lbl, title] = TEXT.en[s.verdict];
  $('printout').innerHTML = `<h2>HemaScope · Malaria screening report</h2>
    <table><tr><td>Sample ID</td><td>${$('sampleId').value}</td><td>Patient ID</td><td>${$('patient').value || '—'}</td></tr>
    <tr><td>Date</td><td>${new Date().toLocaleString()}</td><td>Fields examined</td><td>${s.fields}</td></tr></table>
    <h3>Result: ${lbl}, ${title}</h3>
    <table><tr><td>Red cells</td><td>${s.red}</td><td>Infected</td><td>${s.infected}</td></tr>
    <tr><td>Parasitemia</td><td>${s.parasitemia.toFixed(2)}%</td><td>White cells</td><td>${s.wbc}</td></tr></table>
    ${TEXT[lang].report(s).filter(Boolean).map((p) => `<p dir="${lang === 'ur' ? 'rtl' : 'ltr'}">${p}</p>`).join('')}
    <img src="${$('canvas').toDataURL('image/jpeg', 0.85)}" alt="Annotated field">
    <p><i>Generated on-device by HemaScope (${metrics ? metrics.model : 'YOLO'}). Screening aid only; confirm by microscopy.</i></p>`;
  print();
};

// ---------- performance page ----------
function showMetrics(m) {
  $('perfSrc').textContent = `${m.model} · ${m.test_images} held-out test images · ${m.dataset}`;
  $('homeStats').innerHTML =
    kpi('Malaria slides flagged', `${Math.round((100 * m.slides_caught) / m.slides_infected)}%`, `${m.slides_caught} of ${m.slides_infected} infected test slides called POSITIVE.`) +
    kpi('Flags correct', `${m.infected_precision}%`, 'Of cells marked infected, this many really were.') +
    kpi('Red cells found', `${m.ap50.rbc}%`, 'How well it finds and outlines red cells (AP50).') +
    kpi('Speed', '~1 s', 'Per photo, on an ordinary laptop, offline.');
  $('metrics').innerHTML =
    kpi('Infected slides flagged', `${m.slides_caught}/${m.slides_infected}`, `${Math.round((100 * m.slides_caught) / m.slides_infected)}% of malaria slides called POSITIVE.`) +
    kpi('Precision', `${m.infected_precision}%`, 'Of cells marked infected, this many really were.') +
    kpi('Recall', `${m.infected_recall}%`, 'Of all infected cells, this many were found.') +
    kpi('Red-cell detection', `${m.ap50.rbc}%`, 'AP50: how well it finds and outlines red cells.') +
    kpi('Clean-slide false alarms', `${m.clean_false_alarms}/${m.slides_clean}`, 'Very few clean slides exist in this dataset, so this is rough.');
}

// ---------- start ----------
$('today').textContent = new Date().toDateString();
$('wlCount').textContent = getHistory().length;
setNet(); route(); newSampleId();
loadExtras().then(loadModel);
