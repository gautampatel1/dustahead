/* DustAhead driver app: a small offline layer. The app's own files are kept so it opens instantly and still opens
   without a signal (showing the last storm it loaded); forecasts and official data always come from the network
   first, so nothing stale is ever shown as current when a connection exists. */
const SHELL = 'dustahead-shell-v4';
const FILES = ['./', './driver.js', './manifest.webmanifest', './icon-192.png', '../shared/core.js', '../shared/theme.css'];
self.addEventListener('install', e => { e.waitUntil(caches.open(SHELL).then(c => c.addAll(FILES)).then(() => self.skipWaiting())); });
self.addEventListener('activate', e => { e.waitUntil(caches.keys().then(ks => Promise.all(ks.filter(k => k !== SHELL).map(k => caches.delete(k)))).then(() => self.clients.claim())); });
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin) return;            // official data: straight to the network
  e.respondWith(fetch(e.request).then(r => { if (r.ok) { const copy = r.clone(); caches.open(SHELL).then(c => c.put(e.request, copy)); } return r; })
    .catch(() => caches.match(e.request, { ignoreSearch: u.pathname.endsWith('/') })));
});
self.addEventListener('notificationclick', e => { e.notification.close(); e.waitUntil(self.clients.matchAll({ type: 'window' }).then(cs => cs.length ? cs[0].focus() : self.clients.openWindow('./'))); });
