// HemaScope Express: runs a YOLO11n malaria detector in the browser with onnxruntime-web.
'use strict';

const SIZE = 1024;                       // the model's input is SIZE x SIZE
const NAMES = ['rbc', 'wbc', 'infected'];
const MIN_CONF = [0.25, 0.25, 0.05];     // lowest confidence kept, per class (infected is a screening threshold)
const POSITIVE_CONF = 0.25;              // an infected cell at or above this makes the slide POSITIVE
const UNSURE_CONF = 0.40;                // infected cells below this are listed as "check by eye"
const MIN_CELL_PX = 50;                  // red cells smaller than this (in the photo) mean low resolution
const COLORS = { rbc: '#14b8a6', wbc: '#6366f1', infected: '#ef4444' };

const $ = (id) => document.getElementById(id);
let session = null, last = null, lang = 'en';

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

// ---------- start up ----------
function setNet() {
  $('net').textContent = navigator.onLine ? 'Online' : 'Offline, still works';
  $('net').classList.toggle('off', !navigator.onLine);
}
addEventListener('online', setNet); addEventListener('offline', setNet); setNet();
if ('serviceWorker' in navigator) navigator.serviceWorker.register('sw.js');

async function loadModel() {
  try {
    session = await ort.InferenceSession.create('model/model.onnx', { executionProviders: ['wasm'] });
  } catch (e) {
    status('The AI model is not installed yet (model/model.onnx). Training is in progress.');
  }
}

async function loadExtras() {
  try {
    const samples = await (await fetch('model/samples/samples.json')).json();
    $('gallery').innerHTML = '';
    samples.forEach((s) => {
      const b = document.createElement('button');
      b.className = 'slide';
      b.innerHTML = `<img src="model/samples/${s.file}" alt="Test slide" loading="lazy">
        <span>Expert: ${s.expert.infected} infected / ${s.expert.rbc + s.expert.infected} cells</span>`;
      b.onclick = async () => analyse(await loadImage(`model/samples/${s.file}`), s.expert);
      $('gallery').appendChild(b);
    });
  } catch { $('gallery').innerHTML = '<p class="sub">Test slides appear once the model is installed.</p>'; }
  try { showMetrics(await (await fetch('model/metrics.json')).json()); } catch {}
}

function status(msg) { $('status').hidden = !msg; $('status').textContent = msg || ''; }

function loadImage(src) {
  return new Promise((ok, fail) => { const i = new Image(); i.onload = () => ok(i); i.onerror = fail; i.src = src; });
}

$('file').onchange = async (e) => {
  const f = e.target.files[0]; if (!f) return;
  const url = URL.createObjectURL(f);
  analyse(await loadImage(url), null);
};

// ---------- the model ----------
function toTensor(img) {
  const scale = Math.min(SIZE / img.width, SIZE / img.height);
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  const padX = (SIZE - w) / 2, padY = (SIZE - h) / 2;
  const c = new OffscreenCanvas(SIZE, SIZE), g = c.getContext('2d');
  g.fillStyle = 'rgb(114,114,114)'; g.fillRect(0, 0, SIZE, SIZE);
  g.drawImage(img, padX, padY, w, h);
  const px = g.getImageData(0, 0, SIZE, SIZE).data, n = SIZE * SIZE;
  const t = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    t[i] = px[i * 4] / 255; t[n + i] = px[i * 4 + 1] / 255; t[2 * n + i] = px[i * 4 + 2] / 255;
  }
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

async function detect(img) {
  const { tensor, scale, padX, padY } = toTensor(img);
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
  // An infected cell is also a red cell: drop the duplicate red-cell box under it.
  const inf = kept.filter((b) => b.cls === 'infected');
  kept = kept.filter((b) => b.cls !== 'rbc' || !inf.some((f) => iou(f, b) > 0.5));
  return kept;
}

// ---------- results ----------
function summarise(boxes, img) {
  const count = (c) => boxes.filter((b) => b.cls === c).length;
  const infected = count('infected'), healthy = count('rbc'), wbc = count('wbc');
  const red = healthy + infected;
  const strong = boxes.filter((b) => b.cls === 'infected' && b.conf >= POSITIVE_CONF).length;
  const unsure = boxes.filter((b) => b.cls === 'infected' && b.conf < UNSURE_CONF).length;
  const widths = boxes.filter((b) => b.cls === 'rbc').map((b) => b.x2 - b.x1).sort((a, b) => a - b);
  const cellPx = widths.length ? widths[widths.length >> 1] : 0;
  const lowRes = widths.length > 0 && cellPx < MIN_CELL_PX;
  let verdict = strong ? 'pos' : infected ? 'poss' : 'neg';
  if (lowRes && verdict === 'pos') verdict = 'poss';
  return { infected, red, wbc, strong, unsure, lowRes, cellPx, verdict,
           parasitemia: red ? (100 * infected) / red : 0, w: img.width, h: img.height };
}

function draw(img, boxes) {
  const c = $('canvas'), g = c.getContext('2d');
  c.width = img.width; c.height = img.height;
  g.drawImage(img, 0, 0);
  const lw = Math.max(2, img.width / 500);
  for (const b of boxes) {
    if (b.cls === 'rbc' && !$('showRbc').checked) continue;
    g.strokeStyle = COLORS[b.cls]; g.lineWidth = b.cls === 'infected' ? lw * 1.6 : lw;
    g.setLineDash(b.cls === 'infected' && b.conf < UNSURE_CONF ? [lw * 3, lw * 2] : []);
    g.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);
  }
}

const TEXT = {
  en: {
    pos: ['Malaria parasites detected', 'Confirm by microscopy before treatment.'],
    poss: ['Possible malaria', 'Weak or uncertain detections. Re-check by eye or retake the photo.'],
    neg: ['No parasites detected', 'In this field only. Check more fields if malaria is suspected.'],
    cells: 'Red cells', inf: 'Infected', para: 'Parasitemia', wbc: 'White cells',
    report: (s) => [
      `HemaScope counted ${s.red} red cells, of which ${s.infected} look infected (parasitemia ${s.parasitemia.toFixed(1)}%). It also found ${s.wbc} white cell${s.wbc === 1 ? '' : 's'}.`,
      s.strong ? `${s.strong} infected cell${s.strong === 1 ? ' was' : 's were'} detected with good confidence.` : 'No infected cell reached the confidence needed for a positive result.',
      s.unsure ? `${s.unsure} detection${s.unsure === 1 ? ' is' : 's are'} uncertain (dashed boxes): check ${s.unsure === 1 ? 'it' : 'them'} by eye.` : '',
      s.lowRes ? `The photo is low resolution (cells about ${Math.round(s.cellPx)} px wide). Retake it at full size; results may be unreliable.` : '',
      'Screening aid only, not a diagnosis. Trained on P. vivax lab images.',
    ],
  },
  ur: {
    pos: ['ملیریا کے جراثیم ملے ہیں', 'علاج سے پہلے مائیکروسکوپ سے تصدیق کریں۔'],
    poss: ['ملیریا کا امکان', 'نتائج کمزور یا غیر یقینی ہیں۔ آنکھ سے دوبارہ دیکھیں یا تصویر دوبارہ لیں۔'],
    neg: ['کوئی جراثیم نہیں ملے', 'صرف اس حصے میں۔ شک ہو تو سلائیڈ کے اور حصے دیکھیں۔'],
    cells: 'سرخ خلیے', inf: 'متاثرہ', para: 'پیراسیٹیمیا', wbc: 'سفید خلیے',
    report: (s) => [
      `ہیما اسکوپ نے ${s.red} سرخ خلیے گنے، جن میں سے ${s.infected} متاثرہ لگتے ہیں (پیراسیٹیمیا ${s.parasitemia.toFixed(1)}٪)۔ ${s.wbc} سفید خلیے بھی ملے۔`,
      s.strong ? `${s.strong} متاثرہ خلیے اچھے اعتماد کے ساتھ ملے۔` : 'کوئی متاثرہ خلیہ مثبت نتیجے کے لیے کافی اعتماد تک نہیں پہنچا۔',
      s.unsure ? `${s.unsure} نشانات غیر یقینی ہیں (ٹوٹی لکیر والے خانے)، انہیں آنکھ سے دیکھیں۔` : '',
      s.lowRes ? 'تصویر کی ریزولوشن کم ہے۔ پوری سائز کی تصویر دوبارہ لیں، نتائج غلط ہو سکتے ہیں۔' : '',
      'یہ صرف اسکریننگ ہے، تشخیص نہیں۔',
    ],
  },
};

function render() {
  if (!last) return;
  const s = last.summary, T = TEXT[lang], [title, note] = T[s.verdict];
  draw(last.img, last.boxes);
  $('verdict').className = `verdict ${s.verdict}`;
  $('verdict').innerHTML = `${title}<small>${note}</small>`;
  const exp = last.expert ? ` <small class="sub">expert ${last.expert.infected}</small>` : '';
  $('counts').innerHTML = `
    <div><dt>${T.cells}</dt><dd>${s.red}</dd></div>
    <div><dt>${T.inf}</dt><dd>${s.infected}${exp}</dd></div>
    <div><dt>${T.para}</dt><dd>${s.parasitemia.toFixed(1)}%</dd></div>
    <div><dt>${T.wbc}</dt><dd>${s.wbc}</dd></div>`;
  $('report').dir = lang === 'ur' ? 'rtl' : 'ltr';
  $('report').innerHTML = T.report(s).filter(Boolean).map((p) => `<p>${p}</p>`).join('');
  $('timing').textContent = `Analysed on this device in ${last.ms} ms · ${s.w}×${s.h} px`;
}

async function analyse(img, expert) {
  if (!session) { status('The AI model is not installed yet. Training is in progress.'); return; }
  status('Analysing…');
  await new Promise((r) => setTimeout(r, 30)); // let the message paint
  const t0 = performance.now();
  const boxes = await detect(img);
  last = { img, boxes, expert, ms: Math.round(performance.now() - t0), summary: summarise(boxes, img) };
  status('');
  $('result').hidden = false;
  render();
  $('result').scrollIntoView({ behavior: 'smooth' });
}

function showMetrics(m) {
  const items = [
    [`${m.slides_caught}/${m.slides_infected}`, 'infected test slides flagged as positive'],
    [`${m.infected_precision}%`, 'of infected-cell flags were correct (precision)'],
    [`${m.infected_recall}%`, 'of individual infected cells found (recall)'],
    [`${m.ap50.rbc}%`, 'red-cell detection (AP50)'],
  ];
  $('metrics').innerHTML = items.map(([v, t]) => `<div class="metric"><b>${v}</b><span>${t}</span></div>`).join('') +
    `<p class="sub" style="grid-column:1/-1">Measured on ${m.test_images} held-out test images from ${m.dataset}. ` +
    `Clean slides tested: ${m.slides_clean} (${m.clean_false_alarms} false alarms).</p>`;
}

$('showRbc').onchange = render;
document.querySelectorAll('.lang .chip').forEach((b) => b.onclick = () => {
  lang = b.dataset.lang;
  document.querySelectorAll('.lang .chip').forEach((x) => x.classList.toggle('on', x === b));
  render();
});
$('print').onclick = () => print();

loadModel(); loadExtras();
