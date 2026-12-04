/* DustAhead for drivers. Is dust expected on my stretch of Interstate 10 in the next hour, and would I have been told?
   The stretch comes from the phone's location (with the driver's permission; it never leaves the phone) or from two
   towns. Two modes: Now (official warnings and station reports in real time, plus the model's forecast when its live
   feed is published) and a past date and time, where the page replays that day and lists every notification this
   stretch would have received and whether dust followed. Real-time requests are made only in Now mode. */
'use strict';
(async () => {
  const { C, el, clock, day, short, LEVEL, levelOf } = DA;
  const cat = await DA.loadCatalog(), app = document.getElementById('app'), q = new URLSearchParams(location.search);
  const saved = DA.store.get('driver.state', {});
  const S = Object.assign({ mode: 'replay', storm: cat.storms[0].id, k: null, from: 'Phoenix', to: 'Tucson', notify: false }, saved, { playing: false, me: null, gps: '' });
  for (const key of ['from', 'to', 'storm']) if (q.get(key)) S[key] = q.get(key);
  if (!cat.storms.some(s => s.id === S.storm)) S.storm = cat.storms[0].id;
  if (!cat.towns.includes(S.from)) S.from = 'Phoenix'; if (!cat.towns.includes(S.to)) S.to = 'Tucson';
  let st = await DA.loadStorm(S.storm), timer = null, nowTimer = null, lastLevel = null;
  if (q.get('k')) S.k = +q.get('k'); if (S.k == null || S.k >= st.T) S.k = cat.storms.find(s => s.id === S.storm).peak_k;
  const now = { alerts: null, obs: null, at: null, error: null, live: null };

  const mine = () => { let i = cat.towns.indexOf(S.from), j = cat.towns.indexOf(S.to); if (i > j) [i, j] = [j, i]; if (i === j) { j = Math.min(i + 1, cat.towns.length - 1); i = j - 1; } return Array.from({ length: j - i }, (_, n) => i + n); };
  const model = () => S.mode === 'replay' ? st : now.live;
  function worst(m, k, segs) { let w = null; for (const a of m.alerts[k]) { if (!segs.includes(cat.segments.indexOf(a.segment))) continue; if (!w || LEVEL[levelOf(a)].rank > LEVEL[levelOf(w)].rank || (LEVEL[levelOf(a)].rank === LEVEL[levelOf(w)].rank && a.lead_min < w.lead_min)) w = a; } return w; }
  function outcome(m, n, k) { const e = m.episodes && m.episodes.find(e => e.seg === n && e.start <= k && e.end >= k); return !e ? '' : e.outcome === 'hit' ? (e.lead_min > 0 ? `Dust followed ${e.lead_min} minutes later.` : 'Dust was already there.') : e.outcome === 'false_alarm' ? 'No dust followed.' : 'No station nearby to check.'; }

  function render() {
    const segs = mine(), m = model(), k = m ? (S.mode === 'replay' ? S.k : m.T - 1) : 0, w = m ? worst(m, k, segs) : null, level = m ? levelOf(w) : 'clear';
    const where = w ? short(w.segment) : `${cat.towns[segs[0]]} to ${cat.towns[segs[segs.length - 1] + 1]}`, t = m ? m.t0[k] : new Date().toISOString();
    app.innerHTML = '';
    app.append(el('div', { class: 'bar' }, `<span class="brand">DustAhead</span><div class="t">${S.mode === 'now' ? 'Time now' : 'Showing'}<b>${clock(S.mode === 'now' ? new Date().toISOString() : t)} MST, ${day(S.mode === 'now' ? new Date().toISOString() : t)}</b></div>` +
      `<div class="t state"><b><span class="dot ${S.mode === 'now' ? 'live' : 'replay'}"></span>${S.mode === 'now' ? 'Now' : 'Past storm'}</b>${S.mode === 'now' ? (now.live ? 'forecast ' + DA.ago(t) : 'official data only') : st.title}</div>`));
    const sec = (title, html) => { const s = el('section'); if (title) s.append(el('h2', {}, title)); if (html != null) s.insertAdjacentHTML('beforeend', html); app.append(s); return s; };

    // 1. the answer
    const a1 = sec(null, '');
    if (!m) a1.innerHTML = `<div class="sign"><div class="where">Interstate 10, ${where}</div><div class="msg" style="font-size:22px">No live forecast right now</div></div><p class="do">The forecast model is not publishing at the moment. The official warnings and the latest station reports below are live. To see how the alerts work, choose a past storm.</p>`;
    else a1.innerHTML = `<div class="sign ${level}" role="status"><div class="where">Interstate 10, ${where}</div><div class="msg">${DA.headline(w)}</div></div><p class="do">${DA.advice(level)}</p>` + (w && DA.odds(w) ? `<p class="note">${DA.odds(w)}</p>` : '') +
      `<p class="note">Forecast issued ${clock(t)} MST, ${day(t)}, valid to ${clock(t, cat.leads[cat.leads.length - 1])}.${S.mode === 'replay' && w ? ' What happened: ' + outcome(m, cat.segments.indexOf(w.segment), k) : ''}</p>`;
    if (m) { const rp = m.road_p[k]; a1.insertAdjacentHTML('beforeend', '<div class="leads">' + cat.leads.map((l, i) => `<div><span class="num">${Math.max(...segs.map(n => rp[i][n]))}%</span><span class="small muted">chance of dust by ${clock(t, l)} (${l} min)</span></div>`).join('') + '</div>'); }

    // 2. when and where
    const s2 = sec('When and where');
    const row1 = el('div', { class: 'row' }), mk = (label, node) => { const l = el(/^(SELECT|INPUT)$/.test(node.tagName) ? 'label' : 'div', { class: 'ctl' }); l.append(el('span', {}, label)); l.append(node); return l; };
    const seg = el('div', { class: 'seg' }); [['now', 'Now'], ['replay', 'Past date and time']].forEach(([v, tx]) => { const b = el('button', { type: 'button', class: S.mode === v ? 'on' : '' }, tx); b.onclick = () => setMode(v); seg.append(b); }); row1.append(mk('Show', seg)); s2.append(row1);
    if (S.mode === 'replay') {
      const r = el('div', { class: 'row', style: 'margin-top:8px' }), sel = el('select'); cat.storms.forEach(s => sel.append(el('option', Object.assign({ value: s.id }, s.id === S.storm ? { selected: '' } : {}), `${day(s.start)} · ${s.title}`))); sel.onchange = () => open(sel.value);
      r.append(mk('Date', sel)); const play = el('button', { type: 'button', class: S.playing ? 'on' : '' }, S.playing ? 'Pause' : 'Play the storm'); play.onclick = () => { S.playing = !S.playing; tick(); render(); }; r.append(mk('Playback', play)); s2.append(r);
      const rng = el('input', { type: 'range', min: 0, max: st.T - 1, value: S.k, 'aria-label': 'Time of day' }); rng.oninput = () => { S.k = +rng.value; S.playing = false; tick(); render(); }; const l = mk(`Time: ${clock(st.t0[S.k])} MST (${clock(st.t0[0])} to ${clock(st.t0[st.T - 1])})`, rng); l.style.marginTop = '8px'; s2.append(l);
    }
    const r3 = el('div', { class: 'row', style: 'margin-top:8px' }); for (const key of ['from', 'to']) { const sel = el('select'); cat.towns.forEach(tn => sel.append(el('option', Object.assign({ value: tn }, tn === S[key] ? { selected: '' } : {}), tn))); sel.onchange = () => { S[key] = sel.value; S.gps = ''; lastLevel = null; render(); }; r3.append(mk(key === 'from' ? 'My stretch, from' : 'to', sel)); } s2.append(r3);
    const gps = el('button', { type: 'button', style: 'margin-top:8px; width:100%' }, 'Use my location'); gps.onclick = locate; s2.append(gps);
    s2.append(el('p', { class: 'note' }, S.gps || 'Your location is used on this device only, to pick the stretch of Interstate 10 nearest to you. It is not sent anywhere.'));

    // 3. notifications
    const s3 = sec('Notifications for this stretch');
    if (m) { const log = DA.eventLog(m, k, segs).filter(r => r.kind !== 'off');
      s3.insertAdjacentHTML('beforeend', log.length ? `<p class="note" style="margin-top:0">${S.mode === 'replay' ? `By ${clock(t)} MST you would have received ${log.length} notification${log.length === 1 ? '' : 's'} for this stretch:` : 'Sent so far in this run:'}</p><div class="log">` + log.map(r => `<div><b>${clock(m.t0[r.k])}</b><span class="dot" style="background:${LEVEL[r.level].colour}"></span>${r.text}${S.mode === 'replay' && r.a ? ' <span class="muted">' + outcome(m, cat.segments.indexOf(r.a.segment), r.k) + '</span>' : ''}</div>`).join('') + '</div>' :
        `<p class="note" style="margin-top:0">No notification ${S.mode === 'replay' ? `would have been sent for this stretch by ${clock(t)} MST` : 'has been sent for this stretch in this run'}.</p>`); }
    const perm = typeof Notification === 'undefined' ? 'unsupported' : Notification.permission, nb = el('button', { type: 'button', style: 'margin-top:8px; width:100%', class: S.notify && perm === 'granted' ? 'on' : '' }, S.notify && perm === 'granted' ? 'Notifications are on for this page' : 'Turn on notifications');
    nb.onclick = async () => { if (perm === 'unsupported') return toast('This browser does not support notifications.'); const p = await Notification.requestPermission(); S.notify = p === 'granted'; if (S.notify) notify('DustAhead notifications are on', 'You will be told when an alert switches on for your stretch while this page is open.'); else toast('Notifications were not allowed in the browser.'); render(); }; s3.append(nb);
    s3.append(el('p', { class: 'note' }, 'While this page is open, a notification, a banner and a tone mark every new alert on your stretch, in Now mode and while a past storm plays. For alerts with the page closed, the live service sends to the free ntfy app: subscribe to ' + segs.map(n => `<a href="https://ntfy.sh/dustahead-i10-${String(n + 1).padStart(2, '0')}">dustahead-i10-${String(n + 1).padStart(2, '0')}</a>`).join(', ') + '. Set this up before you drive.'));

    // 4. the stretch through the day, the road, the map
    if (m) {
      const s4 = sec('Your stretch through the run'), c4 = el('canvas'); s4.append(c4); requestAnimationFrame(() => DA.drawSeries(c4, m, k, segs, { height: 230 })); s4.append(el('p', { class: 'note' }, 'Lines: chance of dust 15, 30 and 60 minutes ahead. Amber bands: an alert was shown. Red ticks: a station within 50 km reported dust.'));
      const s5 = sec('The whole road, west to east'), strip = el('div', { style: 'display:flex; gap:2px' }); DA.segState(m, k).forEach(s => strip.append(el('div', { title: short(s.segment), style: `flex:1; height:22px; background:${s.alert ? LEVEL[levelOf(s.alert)].colour : '#4D3A28'}; ${segs.includes(s.n) ? 'outline:2px solid ' + C.blue + '; outline-offset:1px' : ''}` }))); s5.append(strip);
      s5.append(el('p', { class: 'note', style: 'display:flex; justify-content:space-between' }, '<span>California line</span><span>Phoenix</span><span>Tucson</span><span>Lordsburg</span><span>El Paso</span>')); s5.append(el('p', { class: 'note' }, 'Red: dust reported nearby. Amber: a new storm is possible. Brown: no alert. Blue outline: your stretch.'));
      const others = m.alerts[k].filter(a => !segs.includes(cat.segments.indexOf(a.segment))); if (others.length) s5.insertAdjacentHTML('beforeend', '<h2 style="margin-top:12px">Alerts elsewhere</h2>' + others.slice(0, 6).map(a => `<div class="alert" style="border-left-color:${LEVEL[levelOf(a)].colour}"><b>${short(a.segment)}</b><span>${LEVEL[levelOf(a)].name}, ${DA.when(a)}. Chance ${Math.round(a.p_max * 100)}%.</span></div>`).join(''));
      const s6 = sec(`Map, chance of dust by ${clock(t, cat.leads[1])}`), c6 = el('canvas'); s6.append(c6); requestAnimationFrame(() => DA.drawMap(c6, m, k, { layer: 'chance', li: 1, mine: segs, focus: true, me: S.me, aspect: 1.5 })); s6.append(el('p', { class: 'note' }, 'Shading: chance of dust. Red dots: stations reporting dust. White dots: the ends of your stretch.' + (S.me ? ' Blue dot: you.' : '')));
    }

    // 5. real time
    if (S.mode === 'now') {
      const s7 = sec('Official warnings, real time');
      if (now.error) s7.insertAdjacentHTML('beforeend', `<p class="note">The National Weather Service could not be reached (${now.error}).</p>`);
      else if (!now.alerts) s7.insertAdjacentHTML('beforeend', '<p class="note">Loading…</p>');
      else { const d = now.alerts.filter(a => a.dust); s7.insertAdjacentHTML('beforeend', (d.length ? d.map(a => `<div class="alert" style="border-left-color:${C.red}"><b>${a.event}</b><span>${a.areaDesc}. Until ${a.ends ? clock(a.ends) + ' MST' : 'further notice'}.</span></div>`).join('') : `<div class="alert" style="border-left-color:${C.green}"><b>No dust warning or advisory in force</b><span>Arizona and New Mexico, National Weather Service, fetched ${clock(now.at)} MST.</span></div>`)); }
      if (now.obs) { const road = cat.road, a = road[segs[0]], b = road[segs[segs.length - 1] + 1], near = now.obs.filter(o => !o.error && o.lon != null).map(o => Object.assign({ d: Math.min(Math.hypot((o.lon - a[0]) * 93, (o.lat - a[1]) * 111), Math.hypot((o.lon - b[0]) * 93, (o.lat - b[1]) * 111)) }, o)).sort((x, y) => x.d - y.d).slice(0, 4);
        sec('Latest station reports near your stretch', '<table><thead><tr><th>Station</th><th>Reported</th><th>Visibility</th><th>Wind / gust</th></tr></thead><tbody>' + near.map(o => `<tr><td>${o.name}</td><td>${o.time ? DA.ago(o.time) : '–'}</td><td style="color:${o.vis_mi != null && o.vis_mi <= 1 ? C.red : o.vis_mi != null && o.vis_mi <= 3 ? C.amber : C.ink}">${o.vis_mi != null ? o.vis_mi.toFixed(o.vis_mi < 3 ? 1 : 0) + ' mi' : '–'}</td><td>${o.wind_kt != null ? Math.round(o.wind_kt) : '–'} / ${o.gust_kt != null ? Math.round(o.gust_kt) : '–'} kt</td></tr>`).join('') + '</tbody></table><p class="note">Refreshed every 5 minutes while Now is selected. kt = knots.</p>'); }
    }
    app.append(el('div', { class: 'foot' }, DA.DISCLAIMER + ' Reliability figures were measured on the 2025 dust storms, on storms the model had not trained on, against airport weather stations. MST = Mountain Standard Time (Arizona).' + (S.mode === 'replay' ? ' ' + st.note : '')));

    // in-page alert when the stretch gets worse
    if (m) { const key = S.mode + S.storm + segs.join(','); if (lastLevel && lastLevel.key === key && LEVEL[level].rank > LEVEL[lastLevel.level].rank) { toast(`${DA.headline(w)}: ${where}`); DA.beep(); if (S.notify) notify(DA.headline(w), `Interstate 10, ${where}. ${DA.odds(w)}`); } lastLevel = { key, level }; }
    DA.store.set('driver.state', { mode: S.mode, storm: S.storm, k: S.k, from: S.from, to: S.to, notify: S.notify });
    history.replaceState(null, '', `?from=${encodeURIComponent(S.from)}&to=${encodeURIComponent(S.to)}` + (S.mode === 'replay' ? `&storm=${S.storm}&k=${S.k}` : ''));
  }
  function toast(t) { const e = document.getElementById('toast'); e.textContent = t; e.style.display = 'block'; clearTimeout(toast.t); toast.t = setTimeout(() => e.style.display = 'none', 6000); }
  function notify(title, body) { try { if (typeof Notification !== 'undefined' && Notification.permission === 'granted') new Notification(title, { body, tag: 'dustahead' }); } catch (e) { /* some mobile browsers only allow notifications from an installed app */ } }
  function tick() { clearInterval(timer); if (S.playing && S.mode === 'replay') timer = setInterval(() => { S.k = (S.k + 1) % st.T; if (S.k === 0) lastLevel = null; render(); }, 1500); }
  async function open(id) { st = await DA.loadStorm(id); S.storm = id; S.k = cat.storms.find(s => s.id === id).peak_k; S.playing = false; lastLevel = null; tick(); render(); }
  function locate() {
    if (!navigator.geolocation) return toast('This browser cannot give a location.');
    S.gps = 'Finding your location…'; render();
    navigator.geolocation.getCurrentPosition(pos => { const { longitude: lon, latitude: lat } = pos.coords, n = DA.nearestSegment(lon, lat); S.me = [lon, lat];
      if (n.km > 150) { S.gps = `You are about ${Math.round(n.km / 1.609)} miles from Interstate 10 in Arizona and New Mexico, so your location was not used. Choose a stretch by town.`; S.me = null; }
      else { S.from = cat.towns[n.n]; S.to = cat.towns[n.n + 1]; S.gps = `Located ${n.km < 2 ? 'on' : 'about ' + Math.round(n.km / 1.609) + ' miles from'} Interstate 10, between ${S.from} and ${S.to}. Location found ${clock(new Date(pos.timestamp).toISOString())} MST, accurate to about ${Math.round(pos.coords.accuracy)} m.`; lastLevel = null; }
      render(); }, err => { S.gps = err.code === 1 ? 'Location was not allowed. Choose your stretch by town, or allow location for this page in the browser settings.' : 'Your location could not be found. Choose your stretch by town.'; render(); }, { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 });
  }
  async function refreshNow() {
    try { const [a, o] = await Promise.all([DA.nwsAlerts(), DA.nwsObs()]); now.alerts = a; now.obs = o; now.error = null; } catch (e) { now.error = e.message || 'network error'; }
    now.at = new Date().toISOString();
    try { const r = await fetch(DA.base + 'live/meta.json', { cache: 'no-store' }); if (r.ok) { const m = await r.json(); m.T = m.t0.length; m.id = 'live'; now.live = (Date.now() - new Date(m.t0[m.T - 1]).getTime()) < 40 * 60e3 ? m : null; } else now.live = null; } catch (e) { now.live = null; }
    if (S.mode === 'now') render();
  }
  function setMode(v) { if (v === S.mode) return; S.mode = v; S.playing = false; lastLevel = null; tick(); clearInterval(nowTimer); if (v === 'now') { refreshNow(); nowTimer = setInterval(refreshNow, 5 * 60e3); } render(); }
  let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(render, 250); });
  if (S.mode === 'now') { S.mode = 'replay'; setMode('now'); } else render();
})().catch(e => { document.getElementById('app').innerHTML = `<p style="padding:20px">The page could not start: ${e.message}.</p>`; console.error(e); });
