// Service worker: lets the app shell open without a network connection and keeps the large MediaPipe
// files (wasm runtime, landmark models) after their first download.
//   app shell (HTML/CSS/JS/icons): network first, cached copy when offline (so updates still arrive)
//   /vendor/ and /models/ files:    cache first (they are large and never change for a given version)
//   /api/ requests:                 never cached (recognition needs the server; nothing personal is stored here)
const VERSION = 'isl-v2.0.2';
const SHELL = `${VERSION}-shell`;
const ASSETS = `${VERSION}-assets`;
const SHELL_FILES = [
  '/', '/index.html', '/css/style.css', '/manifest.webmanifest',
  '/icons/icon-192.png', '/icons/icon-512.png', '/icons/icon-maskable-512.png',
  '/js/api.js', '/js/calibrate.js', '/js/camcheck.js', '/js/confidence.js', '/js/fingerspell.js', '/js/handassign.js',
  '/js/main.js', '/js/nonmanual.js', '/js/pilot.js', '/js/player.js', '/js/segmenter.js', '/js/speech.js', '/js/tracker.js',
  '/vendor/mediapipe/vision_bundle.mjs',
];

self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(SHELL).then((c) => c.addAll(SHELL_FILES)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (event) => {
  event.waitUntil((async () => {
    for (const key of await caches.keys()) if (!key.startsWith(VERSION)) await caches.delete(key);
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  const url = new URL(req.url);
  if (req.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/')) return;
  if (url.pathname.startsWith('/vendor/') || url.pathname.startsWith('/models/')) {
    event.respondWith((async () => {
      const hit = await caches.match(req);
      if (hit) return hit;
      const res = await fetch(req);
      if (res.ok && !(res.headers.get('content-type') || '').includes('text/html')) {
        const copy = res.clone();
        caches.open(ASSETS).then((c) => c.put(req, copy));
      }
      return res;
    })());
    return;
  }
  event.respondWith((async () => {
    try {
      const res = await fetch(req);
      if (res.ok) { const copy = res.clone(); caches.open(SHELL).then((c) => c.put(req, copy)); }
      return res;
    } catch {
      return (await caches.match(req, { ignoreSearch: true })) || (req.mode === 'navigate' ? caches.match('/index.html') : Response.error());
    }
  })());
});
