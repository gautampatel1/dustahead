/* DustAhead monitoring board. One page, built from panels the user can add, remove, reorder and resize; the layout is
   remembered in the browser. Two modes: Replay (a past storm, any forecast time, playable) and Now (real time: official
   National Weather Service warnings and station observations, and the model's live feed when one is published).
   Real-time requests are made ONLY while Now is selected. */
'use strict';
(async () => {
  const { C, el, clock, day, utc, short, LEVEL, levelOf, when } = DA;
  const cat = await DA.loadCatalog();
  const S = Object.assign({ mode: 'replay', storm: cat.storms[0].id, k: null, li: 1, layer: 'chance', seg: 'auto', whatIf: 0.5, step: 1, playing: false, custom: false, filter: 'all', radius: 50 }, DA.store.get('board.state', {}), { playing: false, custom: false, view: null });
  if (!cat.storms.some(s => s.id === S.storm)) S.storm = cat.storms[0].id;
  const all = await Promise.all(cat.storms.map(s => DA.loadStorm(s.id)));
  const now = { alerts: null, obs: null, hourly: null, at: null, error: null, live: null, sector: 'psw' };
  let st = await DA.loadStorm(S.storm), timer = null, nowTimer = null;
  if (S.k == null || S.k >= st.T) S.k = cat.storms.find(s => s.id === S.storm).peak_k;

  const PRESETS = {
    Overview: [['tiles', 12], ['map', 6, 3], ['p15', 2], ['p30', 2], ['p60', 2], ['sat', 2], ['satv', 2], ['gate', 2], ['alerts', 3], ['log', 3], ['timeline', 7], ['segment', 5], ['scenarios', 8], ['scores', 4], ['threshold', 6], ['reliability', 6]],
    Imagery: [['tiles', 12], ['map', 6, 2], ['sat', 3], ['satv', 3], ['gate', 3], ['rules', 3], ['p15', 4], ['p30', 4], ['p60', 4], ['filmsat', 12], ['filmfc', 12], ['alerts', 6], ['log', 6]],
    Verification: [['tiles', 12], ['scores', 6], ['threshold', 6], ['reliability', 5], ['verify', 3], ['rules', 4], ['scenarios', 8], ['storms', 4], ['timeline', 7], ['segment', 5]],
    'Live now': [['nowwarn', 4], ['nowsat', 4], ['nowfc', 4], ['nowobs', 12], ['nowfeed', 12], ['tiles', 12], ['map', 6, 2], ['p15', 2], ['p30', 2], ['p60', 2], ['alerts', 3], ['log', 3]],
  };
  let layout = DA.store.get('board.layout2', null) || PRESETS.Overview.map(a => a.slice());

  // ---------- helpers
  const lead = () => cat.leads[S.li];
  const stamp = (k, ld) => ld == null ? `observed ${clock(st.t0[k])} MST` : `issued ${clock(st.t0[k])} · valid ${clock(st.t0[k], ld)} MST`;
  const segAuto = () => { let best = 0, bv = -1; for (let n = 0; n < cat.segments.length; n++) { const v = Math.max(...st.road_p[S.k].map(l => l[n])); if (v > bv) { bv = v; best = n; } } return best; };
  const curSeg = () => S.seg === 'auto' ? segAuto() : +S.seg;
  const mapCanvas = (opts, aspect) => { const c = el('canvas'); requestAnimationFrame(() => DA.drawMap(c, st, opts.k ?? S.k, Object.assign({ aspect }, opts))); return c; };
  const needModel = body => { body.innerHTML = '<p class="note">The model’s live feed is not connected, so there is no forecast to draw in real time. Official warnings and station observations are shown in their own panels. Switch to Replay to analyse a past storm.</p>'; };
  const verdict = a => { const ep = DA.verify(st, S.radius).eps.find(e => e.seg === cat.segments.indexOf(a.segment) && e.start <= S.k && e.end >= S.k); return !ep || S.mode === 'now' ? '' : ep.outcome === 'hit' ? ' Dust followed.' : ep.outcome === 'false_alarm' ? ' No dust followed.' : ' No station nearby to check.'; };

  // ---------- panels
  const P = {
    tiles: { title: 'Situation', stamp: () => `forecast issued ${clock(st.t0[S.k])} MST, ${day(st.t0[S.k])}`, model: true, render(b) {
      const al = st.alerts[S.k], rp = st.road_p[S.k][S.li], stn = st.stations[S.k] || [], first = st.alerts.findIndex((a, t) => t <= S.k && a.length);
      const tiles = [[`${al.length} of ${cat.segments.length}`, 'road segments under alert', al.length > 0], [al.filter(a => a.tier !== 'new_storm').length, 'dust nearby: a station within 50 km reports dust'],
        [al.filter(a => a.tier === 'new_storm').length, 'dust possible: no station reports dust yet'], [Math.max(...rp) + '%', `highest chance on the road, valid ${clock(st.t0[S.k], lead())}`],
        [rp.filter(v => v >= S.whatIf * 100).length, `segments at or above the what-if threshold of ${Math.round(S.whatIf * 100)}%`],
        [`${stn.filter(s => s[2] === 1).length} of ${stn.filter(s => s[2] !== 0).length}`, 'reporting stations that report dust now'], [first >= 0 ? clock(st.t0[first]) : 'none', 'first alert of this run, Arizona time']];
      b.innerHTML = `<p class="lede">${DA.situation(st, S.k)}</p><div class="tiles" style="margin-top:8px">` + tiles.map(t => `<div class="tile ${t[2] ? 'hot' : ''}"><span class="num">${t[0]}</span><small>${t[1]}</small></div>`).join('') + '</div>';
    } },
    map: { title: () => `Main map: ${{ chance: 'chance of dust, ' + lead() + ' min ahead', satellite: 'satellite Dust RGB', ground: 'ground gate' }[S.layer]}`, stamp: () => stamp(S.k, S.layer === 'chance' ? lead() : null), model: true, flush: true, render(b) {
      const g = cat.grid, home = [g.lon_min, g.lon_max, g.lat_min, g.lat_max], c = el('canvas'), opts = () => ({ aspect: 1.68, layer: S.layer, li: S.li, truth: S.mode === 'replay', view: S.view, graticule: true, ring: [curSeg(), S.radius], obs: S.mode === 'now' ? now.obs : null });
      const draw = () => DA.drawMap(c, st, S.k, opts()), zoom = (f, lon, lat) => { const v = S.view || home, cx = lon ?? (v[0] + v[1]) / 2, cy = lat ?? (v[2] + v[3]) / 2, hw = Math.max(0.35, Math.min(14, (v[1] - v[0]) / 2 * f)), hh = hw * (v[3] - v[2]) / (v[1] - v[0]), rx = (cx - v[0]) / (v[1] - v[0]), ry = (cy - v[2]) / (v[3] - v[2]); S.view = [cx - 2 * hw * rx, cx + 2 * hw * (1 - rx), cy - 2 * hh * ry, cy + 2 * hh * (1 - ry)]; draw(); label(); };
      const tb = el('div', { style: 'display:flex; gap:6px; align-items:center; padding:6px 10px; border-bottom:1px solid var(--rule); flex-wrap:wrap' }), info = el('span', { class: 'note', style: 'margin:0 0 0 6px' });
      const label = () => { const v = S.view || home; info.textContent = `View ${Math.round((v[1] - v[0]) * 93)} km wide. Dashed blue box: the area the model covers. Blue circle: ${S.radius} km check radius around the selected segment.`; };
      [['Zoom in', () => zoom(0.6)], ['Zoom out', () => zoom(1 / 0.6)], ['Whole area', () => { S.view = null; draw(); label(); }], ['Wider region', () => { S.view = [g.lon_min - 5, g.lon_max + 5, g.lat_min - 2.5, g.lat_max + 2.5]; draw(); label(); }], ['Selected segment', () => { const n = curSeg(), q = cat.road[n], r = cat.road[n + 1]; S.view = null; const cx = (q[0] + r[0]) / 2, cy = (q[1] + r[1]) / 2; S.view = [cx - 1.4, cx + 1.4, cy - 0.7, cy + 0.7]; draw(); label(); }]].forEach(([t, f]) => { const bt = el('button', { type: 'button' }, t); bt.onclick = f; tb.append(bt); });
      tb.append(info); b.append(tb); b.append(c); requestAnimationFrame(() => { draw(); label(); });
      b.append(el('p', { class: 'note', style: 'padding:0 10px 8px 10px' }, 'Scroll to zoom, drag to move, click the road to select a segment. Road: red = dust nearby, amber = dust possible, sand = no alert. Red dots = stations reporting dust; green rings = stations that reported dust at the valid time' + (S.mode === 'now' ? '; squares = live station reports with temperature and wind' : '') + '.'));
      const nearest = ev => { const gq = c._geo; if (!gq) return null; const r = c.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top; let best = null, bd = 16; cat.road.slice(0, -1).forEach((q, n) => { const ax = gq.X(q[0]), ay = gq.Y(q[1]), bx = gq.X(cat.road[n + 1][0]), by = gq.Y(cat.road[n + 1][1]), t = Math.max(0, Math.min(1, ((mx - ax) * (bx - ax) + (my - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1))), d = Math.hypot(mx - ax - t * (bx - ax), my - ay - t * (by - ay)); if (d < bd) { bd = d; best = n; } }); return best; };
      let drag = null;
      c.style.cursor = 'grab'; c.onwheel = ev => { ev.preventDefault(); const gq = c._geo, r = c.getBoundingClientRect(), v = gq.ext; zoom(ev.deltaY < 0 ? 0.8 : 1.25, v[0] + (ev.clientX - r.left) / gq.w * (v[1] - v[0]), v[3] - (ev.clientY - r.top) / gq.h * (v[3] - v[2])); };
      c.onpointerdown = ev => { drag = { x: ev.clientX, y: ev.clientY, v: (c._geo.ext).slice(), moved: false }; c.setPointerCapture(ev.pointerId); };
      c.onpointermove = ev => { if (drag) { const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true; if (drag.moved) { const gq = c._geo, kx = (drag.v[1] - drag.v[0]) / gq.w, ky = (drag.v[3] - drag.v[2]) / gq.h; S.view = [drag.v[0] - dx * kx, drag.v[1] - dx * kx, drag.v[2] + dy * ky, drag.v[3] + dy * ky]; draw(); hideTip(); } return; }
        const n = nearest(ev); if (n == null) return hideTip(); const sg = DA.segState(st, S.k)[n]; showTip(ev, `<b>${short(sg.segment)}</b><br>${LEVEL[levelOf(sg.alert)].name}${sg.alert ? ', ' + when(sg.alert) : ''}<br>` + cat.leads.map((l, i) => `${l} min ahead: ${sg.p[i]}%`).join('<br>')); };
      c.onpointerup = ev => { const was = drag; drag = null; if (was && !was.moved) { const n = nearest(ev); if (n != null) set({ seg: n }); } else label(); };
      c.onmouseleave = hideTip;
    } },
    sat: { title: 'Satellite at issue', stamp: () => clock(st.t0[S.k]) + ' MST', model: true, flush: true, render(b) { b.append(mapCanvas({ layer: 'satellite', labels: false })); } },
    satv: { title: () => `Satellite at valid time, +${lead()} min`, stamp: () => { const k2 = S.k + lead() / cat.step_min; return k2 < st.T && S.mode === 'replay' ? clock(st.t0[k2]) + ' MST' : 'not yet observed'; }, model: true, flush: true, render(b) {
      const k2 = S.k + lead() / cat.step_min; if (S.mode !== 'replay' || k2 >= st.T) { b.classList.remove('flush'); b.innerHTML = '<p class="note" style="padding:8px 10px">The satellite view for the valid time appears here once it exists, so the forecast can be checked against it.</p>'; return; }
      b.append(mapCanvas({ layer: 'satellite', labels: false, k: k2, alertsFrom: S.k })); } },
    gate: { title: 'Ground gate', stamp: () => clock(st.t0[S.k]) + ' MST', model: true, flush: true, render(b) { b.append(mapCanvas({ layer: 'ground', labels: false })); } },
    alerts: { title: 'Alerts in force', stamp: () => `${st.alerts[S.k].length} at ${clock(st.t0[S.k])} MST`, model: true, render(b) {
      const al = st.alerts[S.k]; b.innerHTML = '<div class="scroll">' + (al.length ? al.map(a => `<div class="alert" style="border-left-color:${LEVEL[levelOf(a)].colour}"><b>${short(a.segment)}</b><span>${LEVEL[levelOf(a)].name}, ${when(a)}. Chance ${Math.round(a.p_max * 100)}%.${a.held ? ' Held over.' : ''}${verdict(a)}</span></div>`).join('') : '<div class="alert"><b>No alert at this forecast</b><span>Nothing on the road reaches an alert threshold.</span></div>') + '</div>'; } },
    log: { title: 'Alert log', stamp: () => 'newest first, Arizona time', model: true, render(b) { const rows = DA.eventLog(st, S.k); b.innerHTML = '<div class="scroll log">' + (rows.length ? rows.map(r => `<div><b>${clock(st.t0[r.k])}</b><span class="dot" style="background:${LEVEL[r.level].colour}"></span>${r.text}</div>`).join('') : '<div>No alert has been issued so far in this run.</div>') + '</div>'; } },
    filmsat: { title: 'Satellite, the last hour', stamp: () => 'one frame every 10 minutes, oldest on the left', model: true, render(b) { film(b, k => ({ layer: 'satellite', labels: false, k }), k => clock(st.t0[k]) + ' MST'); } },
    filmfc: { title: () => `Forecast for ${lead()} minutes ahead, the last six issues`, stamp: () => 'issue and valid time under each frame', model: true, render(b) { film(b, k => ({ layer: 'chance', li: S.li, labels: false, k, truth: S.mode === 'replay' }), k => `issued ${clock(st.t0[k])}, valid ${clock(st.t0[k], lead())}`); } },
    timeline: { title: () => `Corridor timeline, ${lead()} minutes ahead`, stamp: () => `${clock(st.t0[0])} to ${clock(st.t0[st.T - 1])} MST, west at the top`, model: true, flush: true, render(b) {
      const c = el('canvas'); b.append(c); requestAnimationFrame(() => DA.drawTimeline(c, st, S.k, S.li)); c.style.cursor = 'pointer';
      c.onmousemove = ev => { const r = c.getBoundingClientRect(), h = c._hit && c._hit(ev.clientX - r.left, ev.clientY - r.top); if (!h) return hideTip(); const a = st.alerts[h.t].find(a => cat.segments.indexOf(a.segment) === h.s); showTip(ev, `<b>${short(cat.segments[h.s])}</b><br>issued ${clock(st.t0[h.t])} MST<br>chance ${st.road_p[h.t][S.li][h.s]}%` + (a ? `<br>${LEVEL[levelOf(a)].name} alert shown` : '')); };
      c.onmouseleave = hideTip; c.onclick = ev => { const r = c.getBoundingClientRect(), h = c._hit && c._hit(ev.clientX - r.left, ev.clientY - r.top); if (h) set({ k: h.t, seg: h.s, playing: false }); }; } },
    segment: { title: () => 'Segment: ' + short(cat.segments[curSeg()]), stamp: () => 'chance at each lead through the run', model: true, flush: true, render(b) {
      const c = el('canvas'); b.append(c); requestAnimationFrame(() => DA.drawSeries(c, st, S.k, [curSeg()], { whatIf: S.whatIf, height: 300 })); c.style.cursor = 'pointer';
      c.onclick = ev => { const r = c.getBoundingClientRect(), h = c._hit(ev.clientX - r.left); if (h) set({ k: h.t, playing: false }); };
      b.append(el('p', { class: 'note', style: 'padding:0 10px 8px 10px' }, 'Amber bands: an alert was shown. Red ticks: a station within 50 km reported dust. Dotted lines: the two alert levels. Blue dashes: your what-if threshold. Click to jump to a time.')); } },
    stations: { title: 'Stations reporting dust', stamp: () => 'count at each forecast time', model: true, flush: true, render(b) { const c = el('canvas'); b.append(c); requestAnimationFrame(() => DA.drawBars(c, st.t0.map(t => clock(t)), st.stations.map(s => s.filter(q => q[2] === 1).length), { mark: S.k, height: 150 })); } },
    verify: { title: 'How the alerts verified', stamp: () => 'this run, per alert episode', model: true, render(b) {
      const V = DA.verify(st, S.radius), n = o => V.eps.filter(e => e.outcome === o).length, leads = V.eps.filter(e => e.lead_min > 0).map(e => e.lead_min).sort((a, b) => a - b);
      const rows = [['hit', `Alert, then dust at a station within ${S.radius} km`, n('hit')], ['false_alarm', 'Alert, stations reported, no dust', n('false_alarm')], ['miss', 'Dust began with no alert in the hour before', V.misses.length], ['unverifiable', `Alert, but no station within ${S.radius} km to check`, n('unverifiable')]];
      b.innerHTML = '<table>' + rows.map(r => `<tr><td><span class="tag ${r[0]}">${r[2]}</span></td><td>${r[1]}</td></tr>`).join('') + '</table>' +
        `<p class="note">${leads.length ? `Where the alert came before the dust, the median notice was ${leads[leads.length >> 1]} minutes.` : 'No alert in this run came before dust at a station.'} An episode is one unbroken alert on one segment. ${st.note}</p>`; } },
    rules: { title: 'Alert rules', stamp: () => 'reliability measured on all 2025 storms', render(b) {
      const T = cat.tiers; b.innerHTML = [['nearby', 'Dust nearby', 'a station within 50 km reports dust', C.red], ['new_storm', 'Dust possible', 'no station within 50 km reports dust', C.amber]].filter(r => T[r[0]]).map(r => { const t = T[r[0]]; return `<div class="alert" style="border-left-color:${r[3]}"><b>${r[1]}</b><span>When ${r[2]} and the chance is ${Math.round(t.thresholds[0] * 100)}% or more. ${Math.round(t.hit_rate * 100)}% of these alerts were followed by dust within an hour; they reached ${Math.round(t.coverage * 100)}% of such cases.</span></div>`; }).join('') +
        `<p class="note">An alert stays on for at least ${cat.min_hold_steps * cat.step_min} minutes. Model: ${cat.models.join(', ')}.</p>`; } },
    scenarios: { title: 'Scenarios: every alert and what followed', stamp: () => `${cat.storms.length} storms, click a row to open it`, render(b) {
      const rows = [];
      all.forEach(m => { const V = DA.verify(m, S.radius); V.eps.forEach(e => rows.push({ m, o: e.outcome, seg: e.seg, k: e.start, end: e.end, tier: e.tier, peak: e.peak, lead: e.lead_min })); V.misses.forEach(e => rows.push({ m, o: 'miss', seg: e.seg, k: e.k, peak: e.peak })); });
      const names = { all: 'All', hit: 'Storm happened, alert given', false_alarm: 'False alarm', miss: 'Missed', unverifiable: 'Could not be checked' }, count = o => o === 'all' ? rows.length : rows.filter(r => r.o === o).length;
      const bar = el('div', { class: 'seg', style: 'margin-bottom:8px; flex-wrap:wrap' }); Object.keys(names).forEach(o => { const bt = el('button', { class: S.filter === o ? 'on' : '' }, `${names[o]} (${count(o)})`); bt.onclick = () => set({ filter: o }); bar.append(bt); }); b.append(bar);
      const show = rows.filter(r => S.filter === 'all' || r.o === S.filter).sort((a, c2) => c2.peak - a.peak);
      const tb = el('div', { class: 'scroll', style: 'max-height:340px' }, '<table><thead><tr><th>Outcome</th><th>Storm</th><th>Segment</th><th>Alert</th><th>Shown (MST)</th><th>Peak chance</th><th>Notice before dust</th></tr></thead><tbody></tbody></table>');
      const body = tb.querySelector('tbody');
      show.forEach(r => { const tr = el('tr', { class: 'click' }, `<td><span class="tag ${r.o}">${{ hit: 'Hit', false_alarm: 'False alarm', miss: 'Missed', unverifiable: 'Unchecked' }[r.o]}</span></td><td>${day(r.m.t0[r.k])}</td><td>${short(cat.segments[r.seg])}</td><td>${r.o === 'miss' ? 'none' : r.tier === 'new_storm' ? 'Dust possible' : 'Dust nearby'}</td><td>${clock(r.m.t0[r.k])}${r.end != null ? ' to ' + clock(r.m.t0[r.end]) : ''}</td><td>${Math.round(r.peak * 100)}%</td><td>${r.o === 'hit' ? (r.lead > 0 ? r.lead + ' min' : 'dust already present') : r.o === 'miss' ? 'no alert' : '–'}</td>`);
        tr.onclick = () => open(r.m.id, r.k, r.seg); body.append(tr); });
      b.append(tb); b.append(el('p', { class: 'note' }, `Check radius ${S.radius} km. ` + 'Hit: a station within the radius reported dust during the alert or within an hour after. False alarm: stations reported and none saw dust. Missed: dust began with no alert in the hour before. Sorted by peak chance, so the most confident false alarms are at the top of that list.')); } },
    storms: { title: 'Storms in the archive', stamp: () => 'click to open', render(b) {
      b.innerHTML = '<div class="scroll"><table><thead><tr><th>Storm</th><th>Run (MST)</th><th>Hits</th><th>False alarms</th><th>Missed</th><th>Median notice</th><th>Held out</th></tr></thead><tbody>' + cat.storms.map(s => `<tr class="click" data-id="${s.id}"><td>${s.title}</td><td>${clock(s.start)} to ${clock(s.end)}</td><td>${s.hits}</td><td>${s.false_alarms}</td><td>${s.misses}</td><td>${s.median_lead_min != null ? s.median_lead_min + ' min' : '–'}</td><td>${s.held_out ? 'yes' : 'no'}</td></tr>`).join('') + '</tbody></table></div>';
      b.querySelectorAll('tr.click').forEach(tr => tr.onclick = () => open(tr.dataset.id)); } },
    nowwarn: { title: 'Official warnings in force, Arizona and New Mexico', stamp: () => now.at ? `National Weather Service, fetched ${clock(now.at)} MST` : 'real time', render(b) {
      if (S.mode !== 'now') return void (b.innerHTML = '<p class="note">Real-time data is fetched only in Now mode. Switch the mode to Now to load the official warnings.</p>');
      if (now.error) return void (b.innerHTML = `<p class="note">The National Weather Service could not be reached (${now.error}). Trying again at the next refresh.</p>`);
      if (!now.alerts) return void (b.innerHTML = '<p class="note">Loading official warnings…</p>');
      const dust = now.alerts.filter(a => a.dust), other = now.alerts.filter(a => !a.dust);
      b.innerHTML = (dust.length ? dust.map(a => `<div class="alert" style="border-left-color:${C.red}"><b>${a.event}</b><span>${a.areaDesc}. Until ${a.ends ? clock(a.ends) + ' MST, ' + day(a.ends) : 'further notice'}.</span></div>`).join('') : `<div class="alert" style="border-left-color:${C.green}"><b>No dust warning or advisory in force</b><span>Arizona and New Mexico, as of ${clock(now.at)} MST.</span></div>`) +
        `<p class="note">${other.length} other weather alert${other.length === 1 ? '' : 's'} in force in the two states${other.length ? ': ' + [...new Set(other.map(a => a.event))].slice(0, 6).join(', ') : ''}.</p>`; } },
    nowobs: { title: 'Regional weather, latest station reports', stamp: () => now.at ? `National Weather Service, fetched ${clock(now.at)} MST` : 'real time', render(b) {
      if (S.mode !== 'now') return void (b.innerHTML = '<p class="note">Real-time data is fetched only in Now mode.</p>');
      if (!now.obs) return void (b.innerHTML = `<p class="note">${now.error ? 'Station reports could not be loaded.' : 'Loading station reports\u2026'}</p>`);
      const f = (v, d = 0, u = '') => v != null ? v.toFixed(d) + u : '\u2013', compass = d => d == null ? '\u2013' : ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'][Math.round(d / 45) % 8];
      const row = o => o.error ? `<tr><td>${o.name} (${o.id})</td><td colspan="9" class="muted">no report available</td></tr>` : `<tr><td>${o.name} (${o.id})</td><td>${o.time ? clock(o.time) + ', ' + DA.ago(o.time) : '\u2013'}</td><td>${f(o.temp_f, 0, '\u00b0F')}</td><td>${f(o.dew_f, 0, '\u00b0F')}</td><td>${f(o.spread_f, 0, '\u00b0F')}</td><td>${f(o.rh, 0, '%')}</td><td>${compass(o.dir)} ${f(o.wind_kt, 0, ' kt')}</td><td style="color:${o.gust_kt >= 30 ? C.red : C.ink}">${f(o.gust_kt, 0, ' kt')}</td><td style="color:${o.vis_mi != null && o.vis_mi <= 1 ? C.red : o.vis_mi != null && o.vis_mi <= 3 ? C.amber : C.ink}">${f(o.vis_mi, o.vis_mi < 3 ? 1 : 0, ' mi')}</td><td>${o.text || '\u2013'}</td></tr>`;
      const ok = now.obs.filter(o => !o.error), avg = k => { const v = ok.map(o => o[k]).filter(q => q != null); return v.length ? v.reduce((a, c) => a + c, 0) / v.length : null; }, mx = k => { const v = ok.filter(o => o[k] != null).sort((a, c) => c[k] - a[k])[0]; return v ? `${Math.round(v[k])} at ${v.name}` : '\u2013'; }, mn = ok.filter(o => o.vis_mi != null).sort((a, c) => a.vis_mi - c.vis_mi)[0];
      b.innerHTML = `<div class="tiles" style="margin-bottom:8px"><div class="tile"><span class="num">${f(avg('temp_f'), 0, '\u00b0F')}</span><small>mean temperature, ${ok.length} stations</small></div><div class="tile"><span class="num">${f(avg('rh'), 0, '%')}</span><small>mean relative humidity</small></div><div class="tile"><span class="num">${mx('wind_kt')}</span><small>strongest wind, knots</small></div><div class="tile"><span class="num">${mx('gust_kt')}</span><small>strongest gust, knots</small></div><div class="tile"><span class="num">${mn ? f(mn.vis_mi, 1) + ' mi at ' + mn.name : '\u2013'}</span><small>lowest visibility</small></div><div class="tile"><span class="num">${ok.filter(o => o.dust).length}</span><small>stations reporting dust or sand</small></div></div>` +
        '<div class="scroll" style="max-height:330px"><table><thead><tr><th>Station</th><th>Report (MST)</th><th>Temp.</th><th>Dew point</th><th>Spread</th><th>Humidity</th><th>Wind</th><th>Gust</th><th>Visibility</th><th>Weather</th></tr></thead><tbody><tr><td colspan="10" class="muted">Along Interstate 10, west to east</td></tr>' + now.obs.filter(o => o.corridor).map(row).join('') + '<tr><td colspan="10" class="muted">Wider region</td></tr>' + now.obs.filter(o => !o.corridor).map(row).join('') + '</tbody></table></div>' +
        '<p class="note">Spread = temperature minus dew point: a large spread means dry air near the ground, which favours dust when the wind is strong. Gusts of 30 knots or more are in red; visibility of 1 mile or less in red, 3 miles or less in amber. kt = knots.</p>'; } },
    nowfc: { title: 'Official hourly forecast along Interstate 10', stamp: () => 'National Weather Service, next 8 hours', render(b) {
      if (S.mode !== 'now') return void (b.innerHTML = '<p class="note">Real-time data is fetched only in Now mode.</p>');
      if (!now.hourly) return void (b.innerHTML = '<p class="note">Loading the official forecast\u2026</p>');
      const ok = now.hourly.filter(h => !h.error); if (!ok.length) return void (b.innerHTML = '<p class="note">The official forecast could not be loaded.</p>');
      b.innerHTML = '<div class="scroll" style="max-height:330px"><table><thead><tr><th>Place</th>' + ok[0].periods.map(q => `<th>${clock(q.t)}</th>`).join('') + '</tr></thead><tbody>' + ok.map(h => `<tr><td>${h.name}</td>` + h.periods.map(q => `<td title="${q.text}"><span style="color:${q.wind_mph >= 25 ? C.red : q.wind_mph >= 15 ? C.amber : C.ink}">${Math.round(q.wind_mph)} mph ${q.dir || ''}</span><br><span class="muted">${Math.round(q.temp_f)}\u00b0F${q.pop ? ', rain ' + q.pop + '%' : ''}</span></td>`).join('') + '</tr>').join('') + '</tbody></table></div><p class="note">Sustained wind and temperature for each hour (Arizona time). Wind of 25 mph or more is in red, 15 mph or more in amber. Hover a cell for the forecast wording.</p>'; } },
    nowsat: { title: 'Live satellite, Dust product', stamp: () => 'NOAA GOES-19, newest image', render(b) {
      if (S.mode !== 'now') return void (b.innerHTML = '<p class="note">The live satellite image is loaded only in Now mode.</p>');
      const names = { psw: 'Pacific Southwest', sr: 'Southern Rockies' }, bar = el('div', { class: 'seg', style: 'margin-bottom:6px' }); Object.keys(names).forEach(k => { const bt = el('button', { type: 'button', class: now.sector === k ? 'on' : '' }, names[k]); bt.onclick = () => { now.sector = k; renderGrid(); }; bar.append(bt); }); b.append(bar);
      const url = `https://cdn.star.nesdis.noaa.gov/GOES19/ABI/SECTOR/${now.sector}/Dust/1200x1200.jpg`; b.append(el('a', { href: url, target: '_blank', rel: 'noopener' }, `<img src="${url}?t=${Math.floor(Date.now() / 300000)}" alt="Latest GOES-19 Dust image, ${names[now.sector]} sector" style="width:100%; display:block">`));
      b.append(el('p', { class: 'note' }, 'Image from the National Oceanic and Atmospheric Administration (NOAA), refreshed every 5 minutes. In this product dust appears pink to magenta. Click to open it full size.')); } },
    scores: { title: () => `Scores at a ${S.radius} km check radius`, stamp: () => 'per alert episode', render(b) {
      const one = DA.episodeScores([DA.verify(st, S.radius)]), allS = DA.episodeScores(all.map(m => DA.verify(m, S.radius))), c = el('canvas'); b.append(c);
      const g = (label, k, good) => ({ label, values: [one[k], allS[k]] });
      requestAnimationFrame(() => DA.drawGroups(c, [g('Alerts that verified', 'hit_rate'), g('Dust onsets caught', 'detection'), g('False-alarm ratio', 'far'), g('Critical Success Index', 'csi')], ['this storm', `all ${all.length} storms`], [C.amber, '#6E8799'], { left: 160 }));
      b.append(el('div', { class: 'tiles', style: 'margin-top:8px' }, [[allS.hits, 'hits'], [allS.false_alarms, 'false alarms'], [allS.misses, 'missed onsets'], [allS.unverifiable, 'could not be checked'], [allS.median_lead != null ? allS.median_lead + ' min' : '\u2013', 'median notice before dust']].map(t => `<div class="tile"><span class="num">${t[0]}</span><small>${t[1]}, all storms</small></div>`).join('')));
      b.append(el('p', { class: 'note' }, 'Alerts that verified = hits / (hits + false alarms). Dust onsets caught = hits / (hits + missed). False-alarm ratio = false alarms / (hits + false alarms). Critical Success Index = hits / (hits + false alarms + missed). Alerts with no station inside the radius are left out. Change the check radius in the controls to see how the scores move.')); } },
    threshold: { title: () => `Threshold analysis, ${lead()} minutes ahead`, stamp: () => `all ${all.length} storms, ${S.radius} km radius`, flush: true, render(b) {
      const sw = DA.sweep(DA.samples(all, S.li, S.radius)), c = el('canvas'); b.append(c); const T = cat.tiers;
      requestAnimationFrame(() => DA.drawXY(c, [{ name: 'dust caught (POD)', colour: C.green, pts: sw.map(r => [r.th, r.pod]) }, { name: 'false-alarm ratio (FAR)', colour: C.red, pts: sw.map(r => [r.th, r.far]) }, { name: 'Critical Success Index (CSI)', colour: C.ink, pts: sw.map(r => [r.th, r.csi]) }],
        { x0: 10, x1: 90, xunit: '%', xlabel: 'alert threshold on the chance of dust', height: 260, marks: [{ x: S.whatIf * 100, colour: C.blue, dash: [6, 4] }].concat(T.nearby ? [{ x: T.nearby.thresholds[0] * 100, colour: C.muted }] : [], T.new_storm ? [{ x: T.new_storm.thresholds[0] * 100, colour: C.muted }] : []) }));
      const r = sw.reduce((a, q) => Math.abs(q.th - S.whatIf * 100) < Math.abs(a.th - S.whatIf * 100) ? q : a), pc = v => v != null ? Math.round(v * 100) + '%' : 'n/a', best = sw.filter(q => q.csi != null).sort((a, q) => q.csi - a.csi)[0];
      b.append(el('p', { class: 'note', style: 'padding:0 10px 8px 10px' }, `At your what-if threshold of ${r.th}% (blue dashes): ${r.hits} hits, ${r.false_alarms} false alarms, ${r.misses} misses; dust caught ${pc(r.pod)}, false-alarm ratio ${pc(r.far)}, Critical Success Index ${pc(r.csi)}.` + (best ? ` The index peaks at ${best.th}% (${pc(best.csi)}).` : '') + ' Grey dotted lines: the two alert thresholds in use. Each sample is one road segment at one forecast, counted as dust if a station within the radius reported dust within the lead time. Six storms that all had dust, so false alarms are under-counted against a normal year.')); } },
    reliability: { title: () => `Reliability, ${lead()} minutes ahead`, stamp: () => 'forecast chance against how often dust followed', flush: true, render(b) {
      const rl = DA.reliability(DA.samples(all, S.li, S.radius)), c = el('canvas'); b.append(c);
      requestAnimationFrame(() => DA.drawGroups(c, rl.map(r => ({ label: `forecast ${r.lo}\u2013${r.hi}%`, values: [(r.lo + r.hi) / 200, r.obs], texts: [`${(r.lo + r.hi) / 2}%`, r.obs != null ? `${Math.round(r.obs * 100)}% of ${r.n}` : 'no cases'] })), ['forecast chance', 'dust actually followed'], ['#6E8799', C.amber], { left: 130 }));
      b.append(el('p', { class: 'note', style: 'padding:0 10px 8px 10px' }, 'A well-calibrated forecast has bars of equal length in each pair. Where the amber bar is shorter, the model was over-confident.')); } },
    nowfeed: { title: 'Model live feed', stamp: () => 'checked every 5 minutes in Now mode', render(b) { b.innerHTML = now.live ? `<div class="alert" style="border-left-color:${C.green}"><b>Connected</b><span>Latest forecast issued ${clock(now.live.t0[now.live.T - 1])} MST (${DA.ago(now.live.t0[now.live.T - 1])}).</span></div>` :
      `<div class="alert" style="border-left-color:${C.idle}"><b>Not connected</b><span>The model runs on the project computer and publishes a forecast every 10 minutes when its live worker is switched on. No live forecast is published at the moment, so the forecast panels show nothing in Now mode.</span></div>`; } },
  };
  for (const [i, ld] of cat.leads.entries()) P['p' + ld] = { title: `Chance, ${ld} min ahead`, stamp: () => 'valid ' + clock(st.t0[S.k], ld) + ' MST', model: true, flush: true, render(b) { b.append(mapCanvas({ layer: 'chance', li: i, labels: false, truth: S.mode === 'replay' })); } };
  function film(b, opts, cap) { const f = el('div', { class: 'film' }); for (let k = Math.max(0, S.k - 5); k <= S.k; k++) { const fig = el('figure'); fig.append(mapCanvas(opts(k))); fig.append(el('figcaption', {}, cap(k))); f.append(fig); } b.append(f); }

  // ---------- tooltip
  const tip = document.getElementById('tip');
  function showTip(ev, html) { tip.innerHTML = html; tip.style.display = 'block'; tip.style.left = Math.min(window.innerWidth - 270, ev.clientX + 14) + 'px'; tip.style.top = (ev.clientY + 14) + 'px'; }
  function hideTip() { tip.style.display = 'none'; }

  // ---------- rendering
  const grid = document.getElementById('grid');
  function renderGrid() {
    grid.classList.toggle('customizing', S.custom); grid.innerHTML = '';
    const modelOk = S.mode === 'replay' || now.live;
    layout.forEach(([id, span, rows], i) => { const p = P[id]; if (!p || (p.model && !modelOk && !S.custom)) return;   // without a live forecast, its panels are left out, not shown empty
      const sec = el('section', { class: 'panel', style: `grid-column: span ${span}` + (rows ? `; grid-row: span ${rows}` : ''), 'data-id': id });
      const tools = el('div', { class: 'tools' }); [['← Earlier', () => move(i, -1)], ['Later →', () => move(i, 1)], ['Narrower', () => size(i, -1)], ['Wider', () => size(i, 1)], ['Remove', () => { layout.splice(i, 1); saveLayout(); }]].forEach(([t, f]) => { const bt = el('button', {}, t); bt.onclick = f; tools.append(bt); });
      sec.append(tools); sec.append(el('header', {}, `<h3>${typeof p.title === 'function' ? p.title() : p.title}</h3><span class="stamp">${p.model && !modelOk ? 'no live forecast' : p.stamp ? p.stamp() : ''}</span>`));
      const body = el('div', { class: 'body' + (p.flush && (!p.model || modelOk) ? ' flush' : '') }); sec.append(body); grid.append(sec);
      try { p.model && !modelOk ? needModel(body) : p.render(body); } catch (e) { body.innerHTML = `<p class="note">This panel could not be drawn (${e.message}).</p>`; console.error(id, e); } });
  }
  function renderBar() {
    const live = S.mode === 'now', t = live ? new Date().toISOString() : st.t0[S.k];
    document.getElementById('bar').innerHTML = `<span class="brand">DustAhead monitoring board</span>` + (live ?
      `<div class="t">Time now<b>${clock(t)} MST, ${day(t)}</b></div><div class="t">Universal time<b>${utc(t)}</b></div><div class="t">Official data<b>${now.at ? 'fetched ' + clock(now.at) + ' MST' : 'loading'}</b></div><div class="t">Refresh<b>every 5 min while Now is on</b></div><div class="t state"><b><span class="dot ${now.error ? 'stale' : 'live'}"></span>Now, real time</b>${now.live ? 'model feed connected' : 'model feed not connected'}</div>` :
      `<div class="t">Forecast issued<b>${clock(t)} MST, ${day(t)}</b></div><div class="t">Universal time<b>${utc(t)}</b></div><div class="t">Valid for<b>${clock(t, cat.leads[0])} to ${clock(t, cat.leads[cat.leads.length - 1])} MST</b></div><div class="t">Run<b>${clock(st.t0[0])} to ${clock(st.t0[st.T - 1])} MST · every ${cat.step_min} min</b></div><div class="t state"><b><span class="dot replay"></span>Replay${S.playing ? ', playing' : ''}</b>${st.title} · forecast ${S.k + 1} of ${st.T}</div>`);
  }
  function renderControls() {
    const c = document.getElementById('controls'); c.innerHTML = '';
    const lab = (text, node, cls) => { const l = el(/^(SELECT|INPUT)$/.test(node.tagName) ? 'label' : 'div', { class: 'ctl' + (cls ? ' ' + cls : '') }); l.append(el('span', {}, text)); l.append(node); c.append(l); return node; };
    const segBtns = (items, cur, f) => { const d = el('div', { class: 'seg' }); items.forEach(([v, t]) => { const b = el('button', { class: v === cur ? 'on' : '', type: 'button' }, t); b.onclick = () => f(v); d.append(b); }); return d; };
    lab('Mode', segBtns([['replay', 'Replay'], ['now', 'Now']], S.mode, v => setMode(v)));
    if (S.mode === 'replay') {
      const sel = el('select'); cat.storms.forEach(s => sel.append(el('option', Object.assign({ value: s.id }, s.id === S.storm ? { selected: '' } : {}), s.title))); sel.onchange = () => open(sel.value); lab('Storm', sel);
      const rng = el('input', { type: 'range', min: 0, max: st.T - 1, value: S.k, 'aria-label': 'Forecast time' }); rng.oninput = () => set({ k: +rng.value, playing: false }, true); lab(`Forecast issued: ${clock(st.t0[S.k])} MST`, rng, 'grow');
      const play = el('button', { type: 'button', class: S.playing ? 'on' : '' }, S.playing ? 'Pause' : 'Play'); play.onclick = () => set({ playing: !S.playing }); lab('Playback', play);
      lab('Play step', segBtns([[1, '10 min'], [3, '30 min'], [6, '1 h']], S.step, v => set({ step: v })));
    }
    lab('Minutes ahead', segBtns(cat.leads.map((l, i) => [i, String(l)]), S.li, v => set({ li: v })));
    lab('Main map layer', segBtns([['chance', 'Chance'], ['satellite', 'Satellite'], ['ground', 'Ground']], S.layer, v => set({ layer: v })));
    const sg = el('select'); sg.append(el('option', { value: 'auto' }, 'Highest chance')); cat.segments.forEach((s, n) => sg.append(el('option', Object.assign({ value: n }, String(S.seg) === String(n) ? { selected: '' } : {}), short(s)))); sg.onchange = () => set({ seg: sg.value === 'auto' ? 'auto' : +sg.value }); lab('Road segment', sg);
    const wi = el('input', { type: 'range', min: 10, max: 90, step: 5, value: Math.round(S.whatIf * 100), style: 'width:120px' }); wi.oninput = () => set({ whatIf: wi.value / 100 }, true); lab(`What-if threshold: ${Math.round(S.whatIf * 100)}%`, wi, 'whatif');
    lab('Check radius', segBtns([[25, '25 km'], [50, '50 km'], [100, '100 km']], S.radius, v => set({ radius: v })));
    const ph = el('div', { style: 'display:flex; gap:6px' }), ti = el('input', { type: 'text', value: S.topic || '', placeholder: 'topic from the phone app', 'aria-label': 'Phone topic', style: 'width:190px' }); ti.onchange = () => { S.topic = ti.value.trim(); if (!S.topic) S.push = false; render(); };
    const pon = el('button', { type: 'button', class: S.push ? 'on' : '' }, S.push ? 'Sending' : 'Off'); pon.onclick = () => { if (!S.topic) return showBanner('Type the topic name shown in the phone app under Alerts, then switch phone alerts on.'); showBanner(''); set({ push: !S.push }); };
    const pte = el('button', { type: 'button' }, 'Test'); pte.onclick = async () => { if (!S.topic) return showBanner('Type the topic name shown in the phone app under Alerts first.'); const ok = await phone(true); showBanner(ok ? 'Test sent to the phone. It should arrive in the ntfy app within a few seconds.' : 'The test could not be sent. Check the connection.'); setTimeout(() => showBanner(''), 6000); };
    ph.append(ti, pon, pte); lab('Phone alerts', ph);
    c.append(el('span', { class: 'spacer' }));
    const pre = el('select'); pre.append(el('option', { value: '' }, 'Choose a layout')); Object.keys(PRESETS).forEach(n => pre.append(el('option', { value: n }, n))); pre.onchange = () => { if (pre.value) { layout = PRESETS[pre.value].map(a => a.slice()); saveLayout(); } }; lab('Layout', pre);
    const cus = el('button', { type: 'button', class: S.custom ? 'on' : '' }, S.custom ? 'Done' : 'Customize'); cus.onclick = () => set({ custom: !S.custom }); lab('Panels', cus);
    const add = el('button', { type: 'button' }, 'Add panel'); add.onclick = ev => addMenu(ev.currentTarget); lab(' ', add);
    const png = el('button', { type: 'button' }, 'Save picture'); png.onclick = () => snap(false); lab('Export', png);
    const pdf = el('button', { type: 'button' }, 'Save PDF'); pdf.onclick = () => snap(true); lab(' ', pdf);
  }
  function render(light) { renderBar(); if (!light) renderControls(); else { const l = document.querySelector('#controls .grow'); if (l && S.mode === 'replay') l.firstChild.textContent = `Forecast issued: ${clock(st.t0[S.k])} MST`; const wl = document.querySelector('#controls .whatif span'); if (wl) wl.textContent = `What-if threshold: ${Math.round(S.whatIf * 100)}%`; } renderGrid(); DA.store.set('board.state', Object.assign({}, S, { view: null })); }
  function set(patch, light) { const wasPlaying = S.playing; Object.assign(S, patch); if (S.playing !== wasPlaying) tick(); render(light && !('playing' in patch && S.playing !== wasPlaying)); }
  async function open(id, k, seg) { st = await DA.loadStorm(id); const meta = cat.storms.find(s => s.id === id); Object.assign(S, { storm: id, k: k != null ? k : meta.peak_k, playing: false, mode: 'replay' }); if (seg != null) S.seg = seg; stopNow(); tick(); render(); window.scrollTo({ top: 0 }); }
  function tick() { clearInterval(timer); if (S.playing && S.mode === 'replay') timer = setInterval(() => { S.k = (S.k + S.step) % st.T; const r = document.querySelector('#controls input[type=range]'); if (r) r.value = S.k; phone(); render(true); }, 2000); }
  /* Phone alerts: while a storm plays (or the live feed updates), every alert that switches on or rises a tier at this step
     is pushed to the phone whose private ntfy topic was typed into the controls. One push per step at most. */
  let pushed = '';
  function phone(test) {
    if (!S.topic || (!S.push && !test)) return; const replay = S.mode === 'replay', app = new URL('../driver/', location.href).href;
    if (test) return DA.ntfyPush(S.topic, { level: 'test', title: 'DustAhead is connected', lines: ['Sent from the monitoring board.', 'Alerts will arrive here while a storm plays on the board.', 'This is a test, not an alert.'] }, app);
    const key = st.id + ':' + st.t0[S.k]; if (key === pushed) return; pushed = key;
    const ev = DA.eventLog(st, S.k).filter(r => r.k > S.k - S.step && r.kind !== 'off').sort((a, b) => DA.LEVEL[b.level].rank - DA.LEVEL[a.level].rank); if (!ev.length) return;
    const a = ev[0].a, lv = ev[0].level, more = new Set(ev.map(r => r.a.segment)).size - 1;
    DA.ntfyPush(S.topic, { level: lv, title: (replay ? 'Replay: ' : '') + (lv === 'nearby' ? (a.lead_min <= 15 ? 'Dust on Interstate 10 now' : `Dust nearby, reaching the road in about ${a.lead_min} min`) : `Dust possible in about ${a.lead_min} min`),
      lines: [`Interstate 10, ${short(a.segment)}` + (more > 0 ? ` and ${more} more stretch${more > 1 ? 'es' : ''}` : ''), `${Math.round(a.p_max * 100)}% chance by ${clock(st.t0[S.k], a.lead_min)} MST`,
        lv === 'nearby' ? 'Slow down now. If you cannot see, pull fully off the road, lights off, foot off the brake.' : 'No dust reported yet. Stay alert and be ready to slow down and pull off.', DA.odds(a)].filter(Boolean)
        .concat(replay ? [`Replay of ${day(st.t0[S.k])} from the monitoring board, not a current alert.`] : []) }, app); }
  function move(i, d) { const j = i + d; if (j < 0 || j >= layout.length) return; [layout[i], layout[j]] = [layout[j], layout[i]]; saveLayout(); }
  function size(i, d) { layout[i][1] = Math.max(2, Math.min(12, layout[i][1] + d)); saveLayout(); }
  function saveLayout() { DA.store.set('board.layout2', layout); renderGrid(); }
  function addMenu(anchor) { const m = document.getElementById('menu'), r = anchor.getBoundingClientRect(), have = new Set(layout.map(a => a[0])); m.innerHTML = '';
    Object.keys(P).filter(id => !have.has(id)).forEach(id => { const b = el('button', { type: 'button' }, typeof P[id].title === 'function' ? P[id].title() : P[id].title); b.onclick = () => { layout.push([id, 4]); m.style.display = 'none'; saveLayout(); }; m.append(b); });
    if (!m.children.length) m.innerHTML = '<span class="note" style="padding:6px;display:block">Every panel is already on the board.</span>';
    m.style.display = 'block'; m.style.top = (r.bottom + window.scrollY + 4) + 'px'; m.style.left = Math.max(8, r.right + window.scrollX - 300) + 'px'; m.style.width = '300px';
    setTimeout(() => document.addEventListener('click', function h(e) { if (!m.contains(e.target)) { m.style.display = 'none'; document.removeEventListener('click', h); } }), 0); }
  async function snap(pdf) { const was = S.custom; if (was) set({ custom: false }); await new Promise(r => setTimeout(r, 350)); const name = `dustahead_${S.mode === 'now' ? 'now' : S.storm}_${(S.mode === 'now' ? new Date().toISOString() : st.t0[S.k]).slice(0, 16).replace(/[:T]/g, '')}`;
    try { await DA.capture(document.body, name, pdf); } catch (e) { showBanner('The export failed: ' + e.message); } if (was) set({ custom: true }); }
  function showBanner(t) { const b = document.getElementById('banner'); b.textContent = t; b.style.display = t ? 'block' : 'none'; }

  // ---------- Now mode: real-time data, fetched only while this mode is on
  async function refreshNow() {
    try { const [a, o] = await Promise.all([DA.nwsAlerts(), DA.nwsObs()]); now.alerts = a; now.obs = o; now.error = null; } catch (e) { now.error = e.message || 'network error'; }
    DA.nwsHourly().then(h => { now.hourly = h; if (S.mode === 'now') renderGrid(); }).catch(() => {});
    now.at = new Date().toISOString();
    now.live = await DA.loadLive(); if (now.live) { st = now.live; S.k = st.T - 1; phone(); }
    if (S.mode === 'now') render(true);
  }
  function stopNow() { clearInterval(nowTimer); nowTimer = null; }
  function setMode(m) { if (m === S.mode) return; S.mode = m; S.playing = false; tick(); stopNow();
    if (m === 'now') { if (!layout.some(a => a[0] === 'nowwarn')) layout = PRESETS['Live now'].map(a => a.slice()); render(); refreshNow(); nowTimer = setInterval(refreshNow, 5 * 60e3); }
    else { DA.loadStorm(S.storm).then(m2 => { st = m2; S.k = Math.min(S.k, st.T - 1); if (layout.some(a => a[0] === 'nowwarn')) layout = DA.store.get('board.layoutReplay', null) || PRESETS.Overview.map(a => a.slice()); render(); }); } }

  document.getElementById('foot').textContent = DA.DISCLAIMER + ' Inputs: GOES (Geostationary Operational Environmental Satellite) imagery, HRRR (High-Resolution Rapid Refresh) weather-model fields and airport weather station reports. Forecasts are made every 10 minutes for 15, 30 and 60 minutes ahead. MST = Mountain Standard Time (Arizona, all year). UTC = Coordinated Universal Time.';
  let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(renderGrid, 200); });
  setInterval(() => { if (S.mode === 'now') renderBar(); }, 30e3);
  if (S.mode === 'now') { S.mode = 'replay'; setMode('now'); } else render();
})().catch(e => { document.body.insertAdjacentHTML('beforeend', `<p style="padding:20px">The board could not start: ${e.message}. Check that the data folder was exported (scripts/37_export_web.py).</p>`); console.error(e); });
