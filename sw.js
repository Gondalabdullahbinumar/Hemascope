// Offline support. App files: network first (always fresh), cache when offline.
// Big, unchanging files (the AI model, CDN libraries, fonts): cache first.
const CACHE = 'hemascope-v13';
const CORE = ['./', 'index.html', 'style.css', 'app.js', 'icon.svg', 'manifest.json'];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(CORE)));
  self.skipWaiting();
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))));
  self.clients.claim();
});
self.addEventListener('fetch', (e) => {
  if (e.request.method !== 'GET') return;
  const url = new URL(e.request.url);
  const heavy = url.origin !== location.origin || url.pathname.endsWith('.onnx') || url.pathname.includes('/samples/');
  e.respondWith(caches.open(CACHE).then(async (cache) => {
    const save = (res) => { if (res.ok || res.type === 'opaque') cache.put(e.request, res.clone()); return res; };
    if (heavy) return (await cache.match(e.request)) || fetch(e.request).then(save);
    try { return save(await fetch(e.request)); } catch { return (await cache.match(e.request)) || Response.error(); }
  }));
});
