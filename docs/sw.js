// Cache-first for pinned third-party libs and app shell so the tool works offline after first use.
const CACHE = 'erx-v1';
self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', (e) => e.waitUntil(
  caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== CACHE).map((k) => caches.delete(k)))).then(() => self.clients.claim())));
self.addEventListener('fetch', (e) => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  const pinned = u.hostname === 'cdn.jsdelivr.net' || u.pathname.includes('/vendor/');
  e.respondWith((async () => {
    const c = await caches.open(CACHE);
    const hit = await c.match(e.request);
    if (hit && pinned) return hit;
    try {
      const res = await fetch(e.request);
      if (res.ok && (pinned || u.origin === location.origin)) c.put(e.request, res.clone());
      return res;
    } catch (err) {
      if (hit) return hit;
      throw err;
    }
  })());
});
