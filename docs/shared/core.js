/* DustAhead shared code for the two web applications (board and driver).
   Data: docs/data, written by scripts/37_export_web.py. Times: forecasts are stored in UTC (Coordinated Universal
   Time) and shown in Arizona time, MST (Mountain Standard Time, UTC-7 all year), with UTC beside it where it matters. */
'use strict';
const DA = (() => {
  const C = { bg: '#1D1611', panel: '#2A1F17', deep: '#17110D', rule: '#4D3A28', ink: '#F4EAD9', muted: '#B9A88F', grid: '#3A2C20',
              red: '#FF5A4D', amber: '#E8A34A', green: '#6FD39A', blue: '#7CC0E8', idle: '#6B5B4A', sand: '#CDBFA8' };
  const RAMP = [[0, [232, 163, 74, 0]], [0.10, [232, 163, 74, 0]], [0.30, [232, 163, 74, 170]], [0.50, [245, 120, 40, 215]], [0.80, [255, 70, 60, 240]], [1, [255, 235, 225, 255]]];
  const ARIZONA = [[-114.81, 32.49], [-111.07, 31.33], [-109.05, 31.33], [-109.05, 37], [-114.05, 37], [-114.05, 36.1], [-114.74, 36.1], [-114.57, 35.2],
                   [-114.63, 34.87], [-114.14, 34.3], [-114.43, 34], [-114.72, 33.4], [-114.5, 33], [-114.72, 32.72], [-114.81, 32.49]];
  const NEW_MEXICO = [[-109.05, 31.33], [-108.21, 31.33], [-108.21, 31.78], [-106.53, 31.78], [-106.62, 32], [-103.06, 32], [-103.04, 37], [-109.05, 37]];
  const DISCLAIMER = 'DustAhead is a research prototype from a Northeastern University course project. It is not an official warning and does not ' +
    'replace the National Weather Service. When a Dust Storm Warning is in effect, follow it.';
  const base = new URL('../data/', document.currentScript.src).href;
  let catalog = null;
  const storms = new Map(), images = new Map();

  // ---------- time
  const MST = -7 * 3600e3;
  const pad = n => String(n).padStart(2, '0');
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  function clock(t, addMin = 0) { const d = new Date(new Date(t).getTime() + addMin * 60e3 + MST); const h = d.getUTCHours(); return `${h % 12 || 12}:${pad(d.getUTCMinutes())} ${h < 12 ? 'AM' : 'PM'}`; }
  function day(t) { const d = new Date(new Date(t).getTime() + MST); return `${d.getUTCDate()} ${MONTHS[d.getUTCMonth()]} ${d.getUTCFullYear()}`; }
  function utc(t, addMin = 0) { const d = new Date(new Date(t).getTime() + addMin * 60e3); return `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`; }
  function ago(t) { const m = Math.round((Date.now() - new Date(t).getTime()) / 60e3); return m < 1 ? 'just now' : m < 120 ? `${m} min ago` : m < 2880 ? `${Math.round(m / 60)} h ago` : `${Math.round(m / 1440)} days ago`; }

  // ---------- data
  async function loadCatalog() { if (!catalog) catalog = await (await fetch(base + 'catalog.json', { cache: 'no-cache' })).json(); return catalog; }
  async function loadStorm(id) {
    if (!storms.has(id)) { const m = await (await fetch(`${base}${id}/meta.json`, { cache: 'no-cache' })).json(); m.T = m.t0.length; storms.set(id, m); }
    return storms.get(id);
  }
  const src = (st, k, f) => (st.base || `${base}${st.id}/`) + f + (st.id === 'live' ? `?v=${encodeURIComponent(st.t0[k])}` : '');
  /* The model's live feed. On the project computer it sits next to the page (data/live). Anywhere else it is read from
     the branch `live` of the project repository, where the live worker publishes it (scripts/38_publish_live.py): one
     request finds the newest commit, and every file is then loaded from that exact commit, so nothing stale is shown. */
  const LIVE = { repo: 'gautampatel1/dustahead', branch: 'live' };
  async function loadLive() {
    const prep = (m, b) => { m.T = m.t0.length; m.id = 'live'; m.base = b; return (Date.now() - new Date(m.t0[m.T - 1]).getTime()) < 40 * 60e3 ? m : null; };
    try { const r = await fetch(base + 'live/meta.json', { cache: 'no-store' }); if (r.ok) { const m = prep(await r.json(), base + 'live/'); if (m) return m; } } catch (e) { /* not on the project computer */ }
    try { const h = await (await fetch(`https://api.github.com/repos/${LIVE.repo}/branches/${LIVE.branch}`, { cache: 'no-store' })).json(); if (!h.commit) return null;
      const b = `https://raw.githubusercontent.com/${LIVE.repo}/${h.commit.sha}/`; return prep(await (await fetch(b + 'meta.json')).json(), b); } catch (e) { return null; }
  }
  /* One push to a phone through the free ntfy service. n = { level, title, lines }; topic = the private topic the phone subscribed to. */
  async function ntfyPush(topic, n, click) {
    const msg = { topic, title: n.title, message: n.lines.join('\n'), tags: [{ nearby: 'rotating_light', possible: 'warning', clear: 'white_check_mark', test: 'bell' }[n.level]], priority: { nearby: 5, possible: 4, clear: 2, test: 3 }[n.level],
      actions: [{ action: 'view', label: 'Official warnings', url: 'https://www.weather.gov/' }] };
    if (click) { msg.click = click; msg.actions.unshift({ action: 'view', label: 'Open DustAhead', url: click, clear: true }); }
    try { return (await fetch('https://ntfy.sh/', { method: 'POST', body: JSON.stringify(msg) })).ok; } catch (e) { return false; }
  }
  function image(url) {
    if (!images.has(url)) images.set(url, new Promise((res, rej) => { const im = new Image(); if (!url.startsWith(base)) im.crossOrigin = 'anonymous'; im.onload = () => res(im); im.onerror = () => rej(new Error('image ' + url)); im.src = url; }));
    return images.get(url);
  }
  const probCache = new Map();
  async function probData(st, k) {                       // {w, h, data: RGBA bytes where R, G, B = chance at the three leads}
    const key = st.id + ':' + k + ':' + st.t0[k];
    if (!probCache.has(key)) {
      const im = await image(src(st, k, `p_${k}.png`));
      const c = document.createElement('canvas'); c.width = im.width; c.height = im.height;
      const x = c.getContext('2d', { willReadFrequently: true }); x.drawImage(im, 0, 0);
      probCache.set(key, { w: im.width, h: im.height, data: x.getImageData(0, 0, im.width, im.height).data });
      if (probCache.size > 160) probCache.delete(probCache.keys().next().value);
    }
    return probCache.get(key);
  }
  function ramp(v) { for (let i = 1; i < RAMP.length; i++) if (v <= RAMP[i][0]) { const [a, ca] = RAMP[i - 1], [b, cb] = RAMP[i], f = (v - a) / (b - a || 1); return ca.map((c, j) => c + (cb[j] - c) * f); } return RAMP[RAMP.length - 1][1]; }
  const LUT = Array.from({ length: 256 }, (_, i) => ramp(i / 255));

  // ---------- wording
  const short = s => s.replace('I-10 ', '').replace(' → ', ' to ');
  const levelOf = a => !a ? 'clear' : a.tier === 'new_storm' ? 'possible' : 'nearby';
  const LEVEL = { nearby: { name: 'Dust nearby', colour: C.red, rank: 2 }, possible: { name: 'Dust possible', colour: C.amber, rank: 1 }, clear: { name: 'No alert', colour: C.idle, rank: 0 } };
  const when = a => a.lead_min <= 15 ? 'now' : `in about ${a.lead_min} minutes`;
  const headline = a => !a ? 'No dust expected in the next hour' : a.tier === 'new_storm' ? `Dust possible ${when(a)}` : `Dust ${when(a)}`;
  const advice = lv => ({ nearby: 'Slow down early. If visibility drops, pull completely off the road, turn off all lights, keep your seat belt on and your foot off the brake, and wait for it to pass.',
    possible: 'No station reports dust yet. Stay alert, check the official warning, and be ready to slow down and pull off.',
    clear: 'Conditions change quickly in the desert. Check again before a long stretch.' })[lv];
  function odds(a) { if (!a || !a.hit_rate) return ''; return a.tier === 'new_storm' ? `About 1 in ${Math.round(1 / a.hit_rate)} alerts like this is followed by dust within an hour.` : `About ${Math.round(a.hit_rate * 5)} in 5 alerts like this are followed by dust within an hour.`; }
  function segState(st, k) { const by = {}; for (const a of st.alerts[k]) by[a.segment] = a; return catalog.segments.map((s, n) => ({ n, segment: s, alert: by[s] || null, p: st.road_p[k].map(l => l[n]) })); }
  function situation(st, k) {
    const al = st.alerts[k]; if (!al.length) return 'No alert on Interstate 10 between the California line and El Paso.';
    const idx = al.map(a => catalog.segments.indexOf(a.segment)).sort((a, b) => a - b), near = al.filter(a => a.tier !== 'new_storm').length;
    const kinds = near && near < al.length ? `${near} with dust already reported nearby, ${al.length - near} for a possible new storm` : near ? 'dust is already reported nearby' : 'no station reports dust yet, so these are possible new storms';
    return `${al.length} of ${catalog.segments.length} road segments are under alert between ${catalog.towns[idx[0]]} and ${catalog.towns[idx[idx.length - 1] + 1]}: ${kinds}.`;
  }
  function eventLog(st, k, only) {                       // newest first: alert switched on, changed tier, or released
    const out = []; let prev = {};
    for (let t = 0; t <= k; t++) {
      const cur = {}; for (const a of st.alerts[t]) { const n = catalog.segments.indexOf(a.segment); if (!only || only.includes(n)) cur[a.segment] = a; }
      for (const s in cur) { const a = cur[s];
        if (!prev[s]) out.push({ k: t, level: levelOf(a), kind: 'on', a, text: `${LEVEL[levelOf(a)].name} on: ${short(s)}, ${Math.round(a.p_max * 100)}%, ${when(a)}` });
        else if (levelOf(a) !== levelOf(prev[s])) out.push({ k: t, level: levelOf(a), kind: 'change', a, text: `Changed to ${LEVEL[levelOf(a)].name.toLowerCase()}: ${short(s)}` }); }
      for (const s in prev) if (!cur[s]) out.push({ k: t, level: 'clear', kind: 'off', text: `Released: ${short(s)}` });
      prev = cur;
    }
    return out.reverse();
  }

  // ---------- map
  function fit(canvas, cssH) { const dpr = Math.min(window.devicePixelRatio || 1, 2), w = canvas.clientWidth || canvas.parentElement.clientWidth || 300; canvas.width = Math.round(w * dpr); canvas.height = Math.round(cssH * dpr); canvas.style.height = cssH + 'px'; const x = canvas.getContext('2d'); x.setTransform(dpr, 0, 0, dpr, 0, 0); return { x, w, h: cssH }; }
  /* opts: layer 'chance' | 'satellite' | 'ground', li (lead index), mine [segment indices], truth, focus, labels, threshold, aspect, alertsFrom (step whose alerts colour the road) */
  async function drawMap(canvas, st, k, o = {}) {
    const g = catalog.grid, road = catalog.road, layer = o.layer || 'chance', li = o.li ?? 1;
    let ext = [g.lon_min, g.lon_max, g.lat_min, g.lat_max];
    if (o.focus && o.mine && o.mine.length) {
      const pts = road.slice(o.mine[0], o.mine[o.mine.length - 1] + 2), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
      const half = Math.max(Math.max(...xs) - Math.min(...xs), (Math.max(...ys) - Math.min(...ys)) * 1.6, 0.9) / 2 + 0.55, cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
      ext = [cx - half, cx + half, cy - half / 1.6, cy + half / 1.6];
    }
    if (o.view) ext = o.view;
    const wcss = canvas.clientWidth || canvas.parentElement.clientWidth || 300;
    const { x, w, h } = fit(canvas, Math.round(wcss / (o.aspect || 1.68)));
    const X = lon => (lon - ext[0]) / (ext[1] - ext[0]) * w, Y = lat => (ext[3] - lat) / (ext[3] - ext[2]) * h;
    const full = [X(g.lon_min), Y(g.lat_max), X(g.lon_max) - X(g.lon_min), Y(g.lat_min) - Y(g.lat_max)];
    x.fillStyle = C.deep; x.fillRect(0, 0, w, h); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
    try {
      if (layer === 'satellite') x.drawImage(await image(src(st, k, `s_${k}.jpg`)), ...full);
      else if (layer === 'ground') { x.globalAlpha = 0.9; x.filter = 'sepia(1) hue-rotate(165deg) saturate(2.2)'; x.drawImage(await image(src(st, k, `g_${k}.png`)), ...full); x.filter = 'none'; x.globalAlpha = 1; }
      else {
        const p = await probData(st, k), off = document.createElement('canvas'); off.width = p.w; off.height = p.h;
        const ox = off.getContext('2d'), id = ox.createImageData(p.w, p.h), thr = o.threshold != null ? o.threshold * 255 : null;
        for (let i = 0; i < p.w * p.h; i++) { const v = p.data[i * 4 + li], c = LUT[v]; id.data[i * 4] = c[0]; id.data[i * 4 + 1] = c[1]; id.data[i * 4 + 2] = c[2]; id.data[i * 4 + 3] = (thr != null && v < thr) ? c[3] * 0.35 : c[3]; }
        ox.putImageData(id, 0, 0); x.drawImage(off, ...full);
      }
    } catch (e) { x.fillStyle = C.muted; x.font = '12px Inter, Arial'; x.fillText('Image not available', 10, 20); }
    const light = layer === 'satellite';
    if (o.graticule) { x.strokeStyle = 'rgba(185,168,143,.18)'; x.lineWidth = 1; x.fillStyle = C.muted; x.font = '10.5px Inter, Arial'; x.textAlign = 'left';
      const stepDeg = (ext[1] - ext[0]) > 9 ? 2 : (ext[1] - ext[0]) > 4 ? 1 : 0.5;
      for (let lon = Math.ceil(ext[0] / stepDeg) * stepDeg; lon < ext[1]; lon += stepDeg) { x.beginPath(); x.moveTo(X(lon), 0); x.lineTo(X(lon), h); x.stroke(); x.fillText(`${Math.abs(lon).toFixed(stepDeg < 1 ? 1 : 0)}\u00b0W`, X(lon) + 3, h - 4); }
      for (let lat = Math.ceil(ext[2] / stepDeg) * stepDeg; lat < ext[3]; lat += stepDeg) { x.beginPath(); x.moveTo(0, Y(lat)); x.lineTo(w, Y(lat)); x.stroke(); x.fillText(`${lat.toFixed(stepDeg < 1 ? 1 : 0)}\u00b0N`, 3, Y(lat) - 3); }
      x.strokeStyle = 'rgba(124,192,232,.5)'; x.setLineDash([5, 4]); x.strokeRect(...full); x.setLineDash([]); }
    if (o.ring) { const [rs, rkm] = o.ring, mx = (road[rs][0] + road[rs + 1][0]) / 2, my = (road[rs][1] + road[rs + 1][1]) / 2; x.strokeStyle = C.blue; x.lineWidth = 1.5; x.setLineDash([4, 3]); x.beginPath(); x.ellipse(X(mx), Y(my), Math.abs(X(mx + rkm / 93) - X(mx)), Math.abs(Y(my + rkm / 111) - Y(my)), 0, 0, 7); x.stroke(); x.setLineDash([]); }
    x.lineWidth = 1; x.strokeStyle = light ? 'rgba(255,255,255,.65)' : '#8A7760';
    for (const poly of [ARIZONA, NEW_MEXICO]) { x.beginPath(); poly.forEach((q, i) => i ? x.lineTo(X(q[0]), Y(q[1])) : x.moveTo(X(q[0]), Y(q[1]))); x.stroke(); }
    const zoomed = (ext[1] - ext[0]) < 7, big = w > 520, lw = o.focus || zoomed ? 6 : big ? 4.5 : 2.6;
    x.lineCap = 'round'; x.lineJoin = 'round'; x.strokeStyle = '#0F0B08'; x.lineWidth = lw + 3; x.beginPath(); road.forEach((q, i) => i ? x.lineTo(X(q[0]), Y(q[1])) : x.moveTo(X(q[0]), Y(q[1]))); x.stroke();
    const states = segState(st, o.alertsFrom ?? k);
    states.forEach(s => { x.strokeStyle = s.alert ? LEVEL[levelOf(s.alert)].colour : C.sand; x.lineWidth = lw + ((o.mine || []).includes(s.n) ? 2 : 0); x.beginPath(); x.moveTo(X(road[s.n][0]), Y(road[s.n][1])); x.lineTo(X(road[s.n + 1][0]), Y(road[s.n + 1][1])); x.stroke(); });
    if (o.mine && o.mine.length) for (const q of [road[o.mine[0]], road[o.mine[o.mine.length - 1] + 1]]) { x.fillStyle = '#fff'; x.strokeStyle = C.blue; x.lineWidth = 3; x.beginPath(); x.arc(X(q[0]), Y(q[1]), big || o.focus ? 6 : 4, 0, 7); x.fill(); x.stroke(); }
    const stn = st.stations[k] || [];
    for (const s of stn) {
      if (o.truth && s[3 + li] === 1) { x.strokeStyle = C.green; x.lineWidth = 2; x.beginPath(); x.arc(X(s[0]), Y(s[1]), big ? 10 : 6, 0, 7); x.stroke(); }
      if (s[2] === 1) { x.fillStyle = C.red; x.strokeStyle = '#fff'; x.lineWidth = 1.2; x.beginPath(); x.arc(X(s[0]), Y(s[1]), big || o.focus ? 6 : 3.5, 0, 7); x.fill(); x.stroke(); }
      else if (big && s[2] === -1) { x.fillStyle = '#8A7760'; x.beginPath(); x.arc(X(s[0]), Y(s[1]), 2.2, 0, 7); x.fill(); }
    }
    for (const ob of (o.obs || [])) { if (ob.error || ob.lon == null) continue; const px = X(ob.lon), py = Y(ob.lat); if (px < 0 || px > w || py < 0 || py > h) continue;
      x.fillStyle = ob.vis_mi != null && ob.vis_mi <= 1 ? C.red : ob.vis_mi != null && ob.vis_mi <= 3 ? C.amber : C.blue; x.strokeStyle = '#0F0B08'; x.lineWidth = 1.5; x.beginPath(); x.rect(px - 5, py - 5, 10, 10); x.fill(); x.stroke();
      x.font = '11px Inter, Arial'; x.textAlign = 'left'; x.fillStyle = C.ink; x.strokeStyle = 'rgba(15,11,8,.85)'; x.lineWidth = 3; const t = `${ob.temp_f != null ? Math.round(ob.temp_f) + '\u00b0F' : ''} ${ob.wind_kt != null ? Math.round(ob.wind_kt) + ' kt' : ''}`; x.strokeText(t, px + 8, py + 4); x.fillText(t, px + 8, py + 4); }
    if (o.me) { x.fillStyle = C.blue; x.strokeStyle = '#fff'; x.lineWidth = 2; x.beginPath(); x.arc(X(o.me[0]), Y(o.me[1]), 7, 0, 7); x.fill(); x.stroke(); }
    if (o.labels !== false && (big || o.focus)) {
      x.font = '11.5px Inter, Arial'; x.textAlign = 'center'; x.fillStyle = C.ink; x.strokeStyle = 'rgba(15,11,8,.85)'; x.lineWidth = 3;
      const pick = o.focus && o.mine ? [o.mine[0], o.mine[o.mine.length - 1] + 1] : zoomed ? catalog.towns.map((_, i) => i) : [1, 4, 11, 15, 18, 22, 24];
      for (const n of pick) { const t = catalog.towns[n], px = X(road[n][0]), py = Y(road[n][1]) - 9; x.strokeText(t, px, py); x.fillText(t, px, py); }
      if (!o.focus) { x.fillStyle = light ? 'rgba(255,255,255,.8)' : '#8A7760'; for (const [t, lon, lat] of [['Arizona', -112.6, 35.3], ['New Mexico', -106.3, 35], ['Mexico', -111.6, 30.85], ['Texas', -104.4, 31.2]]) x.fillText(t, X(lon), Y(lat)); }
    }
    canvas._geo = { X, Y, ext, w, h };
    return canvas;
  }
  function nearestSegment(lon, lat) {                    // {n, km}: the closest point on Interstate 10, flat-earth at 33 N
    const road = catalog.road; let best = { n: 0, km: 1e9 };
    for (let n = 0; n < road.length - 1; n++) { const ax = road[n][0] * 93, ay = road[n][1] * 111, bx = road[n + 1][0] * 93, by = road[n + 1][1] * 111, px = lon * 93, py = lat * 111;
      const t = Math.max(0, Math.min(1, ((px - ax) * (bx - ax) + (py - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1))), d = Math.hypot(px - ax - t * (bx - ax), py - ay - t * (by - ay));
      if (d < best.km) best = { n, km: d }; }
    return best;
  }

  // ---------- charts (canvas)
  function axisTimes(x, st, X, y, n = 7) { x.fillStyle = C.muted; x.font = '11px Inter, Arial'; x.textAlign = 'center'; const step = Math.max(1, Math.round(st.T / n)); for (let t = 0; t < st.T; t += step) x.fillText(clock(st.t0[t]), X(t), y); }
  function drawTimeline(canvas, st, k, li, cssH = 430) {  // road (rows, west at top) by forecast time (columns): chance + alerts shown
    const { x, w, h } = fit(canvas, cssH), L = 168, R = 12, T = 22, B = 26, n = catalog.segments.length;
    const cw = (w - L - R) / st.T, ch = (h - T - B) / n, X = t => L + (t + 0.5) * cw;
    x.fillStyle = C.panel; x.fillRect(0, 0, w, h); x.font = '10.5px Inter, Arial'; x.textBaseline = 'middle';
    for (let s = 0; s < n; s++) { x.fillStyle = C.muted; x.textAlign = 'right'; x.fillText(short(catalog.segments[s]), L - 6, T + (s + 0.5) * ch);
      for (let t = 0; t < st.T; t++) { const v = st.road_p[t][li][s] / 100, c = LUT[Math.round(v * 255)]; x.fillStyle = C.deep; x.fillRect(L + t * cw, T + s * ch, cw - 0.6, ch - 0.6); if (c[3] > 0) { x.fillStyle = `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${c[3] / 255})`; x.fillRect(L + t * cw, T + s * ch, cw - 0.6, ch - 0.6); } } }
    for (let t = 0; t < st.T; t++) for (const a of st.alerts[t]) { const s = catalog.segments.indexOf(a.segment), near = a.tier !== 'new_storm'; x.strokeStyle = near ? '#fff' : C.blue; x.lineWidth = 1.3; x.strokeRect(L + t * cw + 1.2, T + s * ch + 1.2, cw - 3, ch - 3); }
    x.strokeStyle = C.ink; x.setLineDash([3, 3]); x.lineWidth = 1.5; x.beginPath(); x.moveTo(X(k), T - 4); x.lineTo(X(k), h - B + 3); x.stroke(); x.setLineDash([]);
    x.textBaseline = 'alphabetic'; axisTimes(x, st, X, h - 8);
    x.textAlign = 'left'; x.fillStyle = C.muted; x.font = '11px Inter, Arial'; x.fillText('white box = alert shown, dust nearby     blue box = alert shown, dust possible     dashed line = forecast in view', L, 13);
    canvas._hit = (mx, my) => { const t = Math.floor((mx - L) / cw), s = Math.floor((my - T) / ch); return t >= 0 && t < st.T && s >= 0 && s < n ? { t, s } : null; };
  }
  function drawSeries(canvas, st, k, segs, o = {}) {      // chance through the run for a segment (or the max over a stretch) at each lead
    const { x, w, h } = fit(canvas, o.height || 300), L = 40, R = 12, T = 24, B = 40;
    const X = t => L + t / Math.max(1, st.T - 1) * (w - L - R), Y = v => T + (1 - v) * (h - T - B);
    x.fillStyle = C.panel; x.fillRect(0, 0, w, h); x.font = '11px Inter, Arial';
    const on = st.alerts.map(al => al.some(a => segs.includes(catalog.segments.indexOf(a.segment))));
    x.fillStyle = 'rgba(232,163,74,.22)'; for (let t = 0; t < st.T; t++) if (on[t]) x.fillRect(X(t - 0.5), T, X(1) - X(0), h - T - B);
    for (const v of [0, 0.25, 0.5, 0.75, 1]) { x.strokeStyle = C.grid; x.lineWidth = 1; x.beginPath(); x.moveTo(L, Y(v)); x.lineTo(w - R, Y(v)); x.stroke(); x.fillStyle = C.muted; x.textAlign = 'right'; x.fillText(Math.round(v * 100) + '%', L - 6, Y(v) + 4); }
    const cols = [C.ink, C.blue, '#4E86A8'];
    catalog.leads.forEach((ld, li) => { x.strokeStyle = cols[li % 3]; x.lineWidth = li === 0 ? 2.4 : 1.7; x.beginPath(); for (let t = 0; t < st.T; t++) { const v = Math.max(...segs.map(s => st.road_p[t][li][s])) / 100; t ? x.lineTo(X(t), Y(v)) : x.moveTo(X(t), Y(v)); } x.stroke(); });
    const tiers = catalog.tiers || {}; x.setLineDash([2, 3]); x.strokeStyle = C.muted; x.lineWidth = 1;
    for (const key of ['nearby', 'new_storm']) if (tiers[key]) { const v = tiers[key].thresholds[0]; x.beginPath(); x.moveTo(L, Y(v)); x.lineTo(w - R, Y(v)); x.stroke(); }
    if (o.whatIf != null) { x.strokeStyle = C.blue; x.setLineDash([6, 4]); x.beginPath(); x.moveTo(L, Y(o.whatIf)); x.lineTo(w - R, Y(o.whatIf)); x.stroke(); }
    x.setLineDash([]);
    const road = catalog.road; x.strokeStyle = C.red; x.lineWidth = 2.2;
    for (let t = 0; t < st.T; t++) { const dust = (st.stations[t] || []).some(s => s[2] === 1 && segs.some(n => Math.hypot((s[0] - (road[n][0] + road[n + 1][0]) / 2) * 93, (s[1] - (road[n][1] + road[n + 1][1]) / 2) * 111) <= 50)); if (dust) { x.beginPath(); x.moveTo(X(t), h - B + 3); x.lineTo(X(t), h - B + 11); x.stroke(); } }
    x.strokeStyle = C.ink; x.setLineDash([3, 3]); x.lineWidth = 1.5; x.beginPath(); x.moveTo(X(k), T); x.lineTo(X(k), h - B); x.stroke(); x.setLineDash([]);
    axisTimes(x, st, X, h - 14, w < 420 ? 4 : 7);
    x.textAlign = 'left'; let lx = L; catalog.leads.forEach((ld, li) => { x.fillStyle = cols[li % 3]; x.fillRect(lx, 8, 14, 3); x.fillStyle = C.muted; x.fillText(`${ld} min`, lx + 18, 13); lx += 66; });
    if (w > 420) { x.fillStyle = 'rgba(232,163,74,.5)'; x.fillRect(lx, 5, 12, 10); x.fillStyle = C.muted; x.fillText('alert shown', lx + 16, 13); lx += 88; x.fillStyle = C.red; x.fillRect(lx, 4, 2.5, 11); x.fillStyle = C.muted; x.fillText('station within 50 km reports dust', lx + 8, 13); }
    canvas._hit = mx => { const t = Math.round((mx - L) / (w - L - R) * (st.T - 1)); return t >= 0 && t < st.T ? { t } : null; };
  }
  function drawBars(canvas, labels, values, o = {}) {     // simple vertical bars (counts through time)
    const { x, w, h } = fit(canvas, o.height || 130), L = 30, R = 10, T = 8, B = 22, max = Math.max(1, ...values), bw = (w - L - R) / values.length;
    x.fillStyle = C.panel; x.fillRect(0, 0, w, h); x.font = '11px Inter, Arial';
    for (let v = 0; v <= max; v += Math.max(1, Math.ceil(max / 3))) { const y = T + (1 - v / max) * (h - T - B); x.strokeStyle = C.grid; x.beginPath(); x.moveTo(L, y); x.lineTo(w - R, y); x.stroke(); x.fillStyle = C.muted; x.textAlign = 'right'; x.fillText(v, L - 6, y + 4); }
    values.forEach((v, i) => { x.fillStyle = i === o.mark ? C.ink : '#6E8799'; const bh = v / max * (h - T - B); x.fillRect(L + i * bw + 1, h - B - bh, Math.max(1, bw - 2), bh); });
    x.fillStyle = C.muted; x.textAlign = 'center'; const step = Math.max(1, Math.round(values.length / 7)); for (let i = 0; i < values.length; i += step) x.fillText(labels[i], L + (i + 0.5) * bw, h - 6);
  }

  // ---------- real time: official warnings and station observations from the National Weather Service public API
  // [station, name, on the Interstate 10 corridor?]; the others give the wider region
  const NOW_STATIONS = [['KBLH', 'Blythe', 1], ['KGYR', 'Goodyear', 1], ['KPHX', 'Phoenix', 1], ['KIWA', 'Mesa Gateway', 1], ['KCGZ', 'Casa Grande', 1], ['KTUS', 'Tucson', 1], ['KSAD', 'Safford', 1], ['KLSB', 'Lordsburg', 1], ['KDMN', 'Deming', 1], ['KLRU', 'Las Cruces', 1], ['KELP', 'El Paso', 1],
    ['KNYL', 'Yuma', 0], ['KFLG', 'Flagstaff', 0], ['KINW', 'Winslow', 0], ['KDUG', 'Douglas', 0], ['KABQ', 'Albuquerque', 0], ['KROW', 'Roswell', 0], ['KALM', 'Alamogordo', 0], ['KLAS', 'Las Vegas', 0]];
  const FORECAST_POINTS = [['Phoenix', 33.43, -112.02], ['Casa Grande', 32.88, -111.75], ['Tucson', 32.13, -110.95], ['Willcox', 32.25, -109.83], ['Lordsburg', 32.35, -108.71], ['Las Cruces', 32.31, -106.78], ['El Paso', 31.81, -106.38]];
  async function nwsAlerts() {
    const out = [];
    for (const area of ['AZ', 'NM']) { const r = await fetch(`https://api.weather.gov/alerts/active?area=${area}`, { headers: { Accept: 'application/geo+json' } }); if (!r.ok) throw new Error('alerts ' + r.status);
      for (const f of (await r.json()).features || []) { const p = f.properties; out.push({ area, event: p.event, dust: /dust/i.test(p.event), headline: p.headline, areaDesc: p.areaDesc, sent: p.sent, ends: p.ends || p.expires, severity: p.severity }); } }
    return out.sort((a, b) => (b.dust - a.dust) || a.event.localeCompare(b.event));
  }
  async function nwsObs() {
    return Promise.all(NOW_STATIONS.map(async ([id, name, corridor]) => { try { const r = await fetch(`https://api.weather.gov/stations/${id}/observations/latest`, { headers: { Accept: 'application/geo+json' } }); if (!r.ok) throw new Error(r.status); const f = await r.json(), p = f.properties, c = f.geometry && f.geometry.coordinates;
      const mi = p.visibility && p.visibility.value != null ? p.visibility.value / 1609.34 : null, kt = v => v && v.value != null ? v.value / 1.852 : null;
      const v = q => q && q.value != null ? q.value : null, tc = v(p.temperature), td = v(p.dewpoint);
      return { id, name, corridor, lon: c && c[0], lat: c && c[1], time: p.timestamp, vis_mi: mi, wind_kt: kt(p.windSpeed), gust_kt: kt(p.windGust), dir: v(p.windDirection), temp_f: tc != null ? tc * 9 / 5 + 32 : null, dew_f: td != null ? td * 9 / 5 + 32 : null,
        spread_f: tc != null && td != null ? (tc - td) * 9 / 5 : null, rh: v(p.relativeHumidity), hpa: v(p.barometricPressure) != null ? v(p.barometricPressure) / 100 : null, text: p.textDescription || '', dust: /dust|sand/i.test(p.textDescription || '') };
    } catch (e) { return { id, name, corridor, error: String(e.message || e) }; } }));
  }
  async function nwsHourly(hours = 8) {              // the official hourly forecast at points along the road
    return Promise.all(FORECAST_POINTS.map(async ([name, lat, lon]) => { try { const pt = await (await fetch(`https://api.weather.gov/points/${lat},${lon}`)).json(), h = await (await fetch(pt.properties.forecastHourly)).json();
      return { name, periods: h.properties.periods.slice(0, hours).map(q => ({ t: q.startTime, temp_f: q.temperatureUnit === 'F' ? q.temperature : q.temperature * 9 / 5 + 32, wind_mph: parseFloat(q.windSpeed) || 0, dir: q.windDirection, text: q.shortForecast, pop: q.probabilityOfPrecipitation && q.probabilityOfPrecipitation.value, rh: q.relativeHumidity && q.relativeHumidity.value })) };
    } catch (e) { return { name, error: String(e.message || e) }; } }));
  }


  // ---------- verification in the browser, for any check radius (mirrors scripts/37_export_web.py)
  const vcache = new Map();
  function nearDust(st, R) {                             // per forecast and segment: 1 dust reported within R km, 0 stations report but no dust, -1 no station
    const key = st.id + ':' + R + ':' + st.T; if (vcache.has(key)) return vcache.get(key);
    const road = catalog.road, mid = road.slice(0, -1).map((q, n) => [(q[0] + road[n + 1][0]) / 2, (q[1] + road[n + 1][1]) / 2]);
    const out = st.stations.map(list => mid.map(m => { let seen = false; for (const s of list) { if (s[2] === 0) continue; if (Math.hypot((s[0] - m[0]) * 93, (s[1] - m[1]) * 111) <= R) { if (s[2] === 1) return 1; seen = true; } } return seen ? 0 : -1; }));
    vcache.set(key, out); return out;
  }
  function verify(st, R = 50) {
    const key = 'v' + st.id + ':' + R + ':' + st.T; if (vcache.has(key)) return vcache.get(key);
    const nd = nearDust(st, R), n = catalog.segments.length, on = st.alerts.map(al => { const row = new Array(n).fill(null); for (const a of al) row[catalog.segments.indexOf(a.segment)] = a; return row; }), eps = [], misses = [];
    for (let s = 0; s < n; s++) {
      for (let t = 0; t < st.T; t++) { if (!on[t][s]) continue; let e = t; while (e + 1 < st.T && on[e + 1][s]) e++;
        const end = Math.min(st.T - 1, e + 6); let first = null, seen = false, peak = 0; for (let q = t; q <= end; q++) { if (nd[q][s] === 1 && first == null) first = q; if (nd[q][s] >= 0) seen = true; } for (let q = t; q <= e; q++) peak = Math.max(peak, on[q][s].p_max);
        const already = nd[t][s] === 1 || (t > 0 && nd[t - 1][s] === 1);
        eps.push({ seg: s, start: t, end: e, tier: on[t][s].tier || 'nearby', peak, outcome: first != null ? 'hit' : seen ? 'false_alarm' : 'unverifiable', lead_min: first == null || already ? null : (first - t) * 10 }); t = e; }
      for (let t = 0; t < st.T; t++) { if (nd[t][s] !== 1) continue; let before = false, alerted = false; for (let q = Math.max(0, t - 6); q <= t; q++) { if (q < t && nd[q][s] === 1) before = true; if (on[q][s]) alerted = true; } if (!before && !alerted) { let peak = 0; for (let q = Math.max(0, t - 6); q <= t; q++) peak = Math.max(peak, ...st.road_p[q].map(l => l[s])); misses.push({ seg: s, k: t, peak: peak / 100 }); } }
    }
    const res = { eps, misses }; vcache.set(key, res); return res;
  }
  function episodeScores(list) {                          // list of verify() results -> counts and the usual scores
    let h = 0, f = 0, m = 0, u = 0; const leads = []; for (const r of list) { for (const e of r.eps) { e.outcome === 'hit' ? h++ : e.outcome === 'false_alarm' ? f++ : u++; if (e.lead_min > 0) leads.push(e.lead_min); } m += r.misses.length; }
    leads.sort((a, b) => a - b); const d = (a, b) => b ? a / b : null;
    return { hits: h, false_alarms: f, misses: m, unverifiable: u, hit_rate: d(h, h + f), detection: d(h, h + m), far: d(f, h + f), csi: d(h, h + f + m), median_lead: leads.length ? leads[leads.length >> 1] : null };
  }
  function samples(storms, li, R) {                       // every (forecast, segment) with a station to check: [chance 0-100, dust within the lead time 0/1]
    const out = [], steps = Math.ceil(catalog.leads[li] / catalog.step_min);
    for (const st of storms) { const nd = nearDust(st, R); for (let t = 0; t + 1 < st.T; t++) for (let s = 0; s < catalog.segments.length; s++) { let obs = -1; for (let q = t + 1; q <= Math.min(st.T - 1, t + steps); q++) { if (nd[q][s] === 1) { obs = 1; break; } if (nd[q][s] === 0) obs = 0; } if (obs >= 0) out.push([st.road_p[t][li][s], obs]); } }
    return out;
  }
  function sweep(sm) { return Array.from({ length: 17 }, (_, i) => 10 + i * 5).map(th => { let h = 0, f = 0, m = 0; for (const [p, o] of sm) { if (p >= th) o ? h++ : f++; else if (o) m++; } return { th, hits: h, false_alarms: f, misses: m, pod: h + m ? h / (h + m) : null, far: h + f ? f / (h + f) : null, csi: h + f + m ? h / (h + f + m) : null }; }); }
  function reliability(sm) { return Array.from({ length: 10 }, (_, i) => { const lo = i * 10, hi = lo + 10, inb = sm.filter(([p]) => p >= lo && (p < hi || (i === 9 && p <= 100))); return { lo, hi, n: inb.length, obs: inb.length ? inb.filter(q => q[1]).length / inb.length : null }; }); }
  function drawXY(canvas, series, o = {}) {              // lines on a 0-1 vertical scale; x from o.x0 to o.x1; optional vertical markers
    const { x, w, h } = fit(canvas, o.height || 250), L = 40, R = 12, T = 24, B = 34, X = v => L + (v - o.x0) / (o.x1 - o.x0) * (w - L - R), Y = v => T + (1 - v) * (h - T - B);
    x.fillStyle = C.panel; x.fillRect(0, 0, w, h); x.font = '11px Inter, Arial';
    for (const v of [0, 0.25, 0.5, 0.75, 1]) { x.strokeStyle = C.grid; x.beginPath(); x.moveTo(L, Y(v)); x.lineTo(w - R, Y(v)); x.stroke(); x.fillStyle = C.muted; x.textAlign = 'right'; x.fillText(Math.round(v * 100) + '%', L - 6, Y(v) + 4); }
    x.textAlign = 'center'; for (let v = o.x0; v <= o.x1; v += o.xstep || 10) x.fillText(v + (o.xunit || ''), X(v), h - 18); if (o.xlabel) x.fillText(o.xlabel, (L + w - R) / 2, h - 4);
    for (const mk of o.marks || []) { x.strokeStyle = mk.colour; x.setLineDash(mk.dash || [4, 3]); x.lineWidth = 1.3; x.beginPath(); x.moveTo(X(mk.x), T); x.lineTo(X(mk.x), h - B); x.stroke(); x.setLineDash([]); }
    let lx = L; x.textAlign = 'left'; for (const sr of series) { x.strokeStyle = sr.colour; x.lineWidth = 2.2; x.beginPath(); let pen = false; for (const [px, py] of sr.pts) { if (py == null) { pen = false; continue; } pen ? x.lineTo(X(px), Y(py)) : x.moveTo(X(px), Y(py)); pen = true; } x.stroke(); x.fillStyle = sr.colour; x.fillRect(lx, 9, 14, 3); x.fillStyle = C.muted; x.fillText(sr.name, lx + 18, 14); lx += 26 + x.measureText(sr.name).width; }
    canvas._x = px => o.x0 + (px - L) / (w - L - R) * (o.x1 - o.x0);
  }
  function drawGroups(canvas, groups, names, colours, o = {}) {   // grouped horizontal bars on a 0-1 scale: groups = [{label, values:[...], texts:[...]}]
    const rowH = 15, gap = 12, L = o.left || 150, R = 64, T = 24, h0 = T + groups.length * (names.length * rowH + gap) + 6, { x, w, h } = fit(canvas, h0), X = v => L + v * (w - L - R);
    x.fillStyle = C.panel; x.fillRect(0, 0, w, h); x.font = '11.5px Inter, Arial'; x.textBaseline = 'middle';
    for (const v of [0, 0.5, 1]) { x.strokeStyle = C.grid; x.beginPath(); x.moveTo(X(v), T - 4); x.lineTo(X(v), h - 4); x.stroke(); }
    let lx = L; names.forEach((nm, i) => { x.fillStyle = colours[i]; x.fillRect(lx, 7, 12, 8); x.fillStyle = C.muted; x.textAlign = 'left'; x.fillText(nm, lx + 16, 11); lx += 30 + x.measureText(nm).width; });
    groups.forEach((g, gi) => { const y0 = T + gi * (names.length * rowH + gap); x.fillStyle = C.ink; x.textAlign = 'right'; x.fillText(g.label, L - 8, y0 + names.length * rowH / 2);
      g.values.forEach((v, i) => { const y = y0 + i * rowH; x.fillStyle = C.deep; x.fillRect(L, y + 1, w - L - R, rowH - 3); if (v != null) { x.fillStyle = colours[i]; x.fillRect(L, y + 1, Math.max(1, X(v) - L), rowH - 3); } x.fillStyle = C.muted; x.textAlign = 'left'; x.fillText(g.texts ? g.texts[i] : v != null ? Math.round(v * 100) + '%' : 'n/a', X(v || 0) + 6, y + rowH / 2); }); });
    x.textBaseline = 'alphabetic';
  }

  // ---------- small helpers
  const el = (tag, attrs = {}, html) => { const e = document.createElement(tag); for (const k in attrs) k === 'class' ? e.className = attrs[k] : e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; };
  const store = { get(k, d) { try { const v = localStorage.getItem('dustahead.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } }, set(k, v) { try { localStorage.setItem('dustahead.' + k, JSON.stringify(v)); } catch (e) { /* storage may be blocked */ } } };
  function beep() { try { const c = new (window.AudioContext || window.webkitAudioContext)(), o = c.createOscillator(), g = c.createGain(); o.frequency.value = 880; o.connect(g); g.connect(c.destination); g.gain.value = 0.08; o.start(); setTimeout(() => { o.stop(); c.close(); }, 450); } catch (e) { /* no audio */ } }
  async function capture(node, name, asPdf) {             // picture or PDF (Portable Document Format) of what is on screen
    const canvas = await html2canvas(node, { backgroundColor: C.bg, scale: Math.min(2, window.devicePixelRatio || 1), useCORS: true, logging: false });
    if (!asPdf) { const a = el('a', { href: canvas.toDataURL('image/png'), download: name + '.png' }); a.click(); return; }
    const { jsPDF } = window.jspdf, pdf = new jsPDF({ orientation: 'landscape', unit: 'pt', format: 'a4' }), pw = pdf.internal.pageSize.getWidth(), ph = pdf.internal.pageSize.getHeight();
    const sliceH = Math.floor(canvas.width * ph / pw);
    for (let y = 0, page = 0; y < canvas.height; y += sliceH, page++) { const part = document.createElement('canvas'); part.width = canvas.width; part.height = Math.min(sliceH, canvas.height - y); part.getContext('2d').drawImage(canvas, 0, -y); if (page) pdf.addPage(); pdf.addImage(part.toDataURL('image/jpeg', 0.92), 'JPEG', 0, 0, pw, part.height * pw / canvas.width); }
    pdf.save(name + '.pdf');
  }
  return { C, DISCLAIMER, LEVEL, base, clock, day, utc, ago, loadCatalog, loadStorm, image, probData, short, levelOf, when, headline, advice, odds, segState, situation, eventLog,
           drawMap, nearestSegment, drawTimeline, drawSeries, drawBars, drawXY, drawGroups, verify, episodeScores, samples, sweep, reliability, nearDust, nwsAlerts, nwsObs, nwsHourly, loadLive, ntfyPush, NOW_STATIONS, el, store, beep, capture, fit, get catalog() { return catalog; } };
})();
