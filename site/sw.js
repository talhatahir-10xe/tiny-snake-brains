// Offline support: serve from this device's cache, refresh the cache in the background.
const CACHE = "tiny-snake-brains";
const CORE = ["./", "index.html", "blog.html", "assets/style.css", "assets/blog.css", "js/bundle.js"];

self.addEventListener("install", (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(CORE)).then(() => self.skipWaiting()));
});
self.addEventListener("activate", (e) => e.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET" || url.origin !== location.origin) return;
  e.respondWith(caches.open(CACHE).then(async (cache) => {
    const cached = await cache.match(e.request, { ignoreSearch: url.pathname.endsWith(".css") });
    const fresh = fetch(e.request).then((r) => { if (r.ok) cache.put(e.request, r.clone()); return r; });
    if (cached) { fresh.catch(() => {}); return cached; }
    return fresh;
  }));
});
