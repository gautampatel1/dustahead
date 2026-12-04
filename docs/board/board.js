/* DustAhead monitoring board. One page, built from panels the user can add, remove, reorder and resize; the layout is
   remembered in the browser. Two modes: Replay (a past storm, any forecast time, playable) and Now (real time: official
   National Weather Service warnings and station observations, and the model's live feed when one is published).
   Real-time requests are made ONLY while Now is selected. */
'use strict';
(async () => {
  const { C, el, clock, day, utc, short, LEVEL, levelOf, when } = DA;
  const cat = await DA.loadCatalog();
  const S = Object.assign({ mode: 'replay', storm: cat.storms[0].id, k: null, li: 1, layer: 'chance', seg: 'auto', whatIf: 0.5, step: 1, playing: false, custom: false, filter: 'all' }, DA.store.get('board.state', {}), { playing: false, custom: false });
  if (!cat.storms.some(s => s.id === S.storm)) S.storm = cat.storms[0].id;
  const all = await Promise.all(cat.storms.map(s => DA.loadStorm(s.id)));
  const now = { alerts: null, obs: null, at: null, error: null, live: null };
  let st = await DA.loadStorm(S.storm), timer = null, nowTimer = null;
  if (S.k == null || S.k >= st.T) S.k = cat.storms.find(s => s.id === S.storm).peak_k;

  const PRESETS = {
    Overview: [['tiles', 12], ['map', 6, 3], ['p15', 2], ['p30', 2], ['p60', 2], ['sat', 2], ['satv', 2], ['gate', 2], ['alerts', 3], ['log', 3], ['timeline', 7], ['segment', 5], ['scenarios', 8], ['verify', 4]],
    Imagery: [['tiles', 12], ['map', 6, 2], ['sat', 3], ['satv', 3], ['gate', 3], ['rules', 3], ['p15', 4], ['p30', 4], ['p60', 4], ['filmsat', 12], ['filmfc', 12], ['alerts', 6], ['log', 6]],
    Verification: [['tiles', 12], ['scenarios', 8], ['verify', 4], ['storms', 7], ['rules', 5], ['timeline', 7], ['segment', 5], ['stations', 6], ['map', 6]],
    'Live now': [['nowwarn', 5], ['nowobs', 7], ['nowfeed', 12], ['tiles', 12], ['map', 6, 2], ['alerts', 3], ['log', 3], ['p15', 2], ['p30', 2], ['p60', 2]],
  };
  let layout = DA.store.get('board.layout', null) || PRESETS.Overview.map(a => a.slice());

  // ---------- helpers
  const lead = () => cat.leads[S.li];
  const stamp = (k, ld) => ld == null ? `observed ${clock(st.t0[k])} MST` : `issued ${clock(st.t0[k])} · valid ${clock(st.t0[k], ld)} MST`;
  const segAuto = () => { let best = 0, bv = -1; for (let n = 0; n < cat.segments.length; n++) { const v = Math.max(...st.road_p[S.k].map(l => l[n])); if (v > bv) { bv = v; best = n; } } return best; };
  const curSeg = () => S.seg === 'auto' ? segAuto() : +S.seg;
  const mapCanvas = (opts, aspect) => { const c = el('canvas'); requestAnimationFrame(() => DA.drawMap(c, st, opts.k ?? S.k, Object.assign({ aspect }, opts))); return c; };
  const needModel = body => { body.innerHTML = '<p class="note">The model’s live feed is not connected, so there is no forecast to draw in real time. Official warnings and station observations are shown in their own panels. Switch to Replay to analyse a past storm.</p>'; };
  const verdict = a => { const ep = st.episodes.find(e => e.seg === cat.segments.indexOf(a.segment) && e.start <= S.k && e.end >= S.k); return !ep || S.mode === 'now' ? '' : ep.outcome === 'hit' ? ' Dust followed.' : ep.outcome === 'false_alarm' ? ' No dust followed.' : ' No station nearby to check.'; };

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
      const c = mapCanvas({ layer: S.layer, li: S.li, truth: S.mode === 'replay' }, 1.68); b.append(c);
      b.append(el('p', { class: 'note', style: 'padding:0 10px 8px 10px' }, 'Road: red = dust nearby, amber = dust possible, sand = no alert. Red dots = stations reporting dust now; green rings = stations that reported dust at the valid time. Move the pointer over the road for values.'));
      c.onmousemove = ev => { const g = c._geo; if (!g) return; const r = c.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top; let best = null, bd = 16;
        cat.road.slice(0, -1).forEach((q, n) => { const ax = g.X(q[0]), ay = g.Y(q[1]), bx = g.X(cat.road[n + 1][0]), by = g.Y(cat.road[n + 1][1]), t = Math.max(0, Math.min(1, ((mx - ax) * (bx - ax) + (my - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2 || 1))), d = Math.hypot(mx - ax - t * (bx - ax), my - ay - t * (by - ay)); if (d < bd) { bd = d; best = n; } });
        if (best == null) return hideTip(); const s = DA.segState(st, S.k)[best];
        showTip(ev, `<b>${short(s.segment)}</b><br>${LEVEL[levelOf(s.alert)].name}${s.alert ? ', ' + when(s.alert) : ''}<br>` + cat.leads.map((l, i) => `${l} min ahead: ${s.p[i]}%`).join('<br>')); };
      c.onmouseleave = hideTip; c.onclick = ev => { const r = c.getBoundingClientRect(); const g = c._geo; if (!g) return; let best = null, bd = 16; cat.road.slice(0, -1).forEach((q, n) => { const d = Math.hypot(ev.clientX - r.left - (g.X(q[0]) + g.X(cat.road[n + 1][0])) / 2, ev.clientY - r.top - (g.Y(q[1]) + g.Y(cat.road[n + 1][1])) / 2); if (d < bd + 20) { bd = d; best = n; } }); if (best != null) set({ seg: best }); };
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
      const n = o => st.episodes.filter(e => e.outcome === o).length, leads = st.episodes.filter(e => e.lead_min > 0).map(e => e.lead_min).sort((a, b) => a - b);
      const rows = [['hit', 'Alert, then dust at a station within 50 km', n('hit')], ['false_alarm', 'Alert, stations reported, no dust', n('false_alarm')], ['miss', 'Dust began with no alert in the hour before', st.misses.length], ['unverifiable', 'Alert, but no station within 50 km to check', n('unverifiable')]];
      b.innerHTML = '<table>' + rows.map(r => `<tr><td><span class="tag ${r[0]}">${r[2]}</span></td><td>${r[1]}</td></tr>`).join('') + '</table>' +
        `<p class="note">${leads.length ? `Where the alert came before the dust, the median notice was ${leads[leads.length >> 1]} minutes.` : 'No alert in this run came before dust at a station.'} An episode is one unbroken alert on one segment. ${st.note}</p>`; } },
    rules: { title: 'Alert rules', stamp: () => 'reliability measured on all 2025 storms', render(b) {
      const T = cat.tiers; b.innerHTML = [['nearby', 'Dust nearby', 'a station within 50 km reports dust', C.red], ['new_storm', 'Dust possible', 'no station within 50 km reports dust', C.amber]].filter(r => T[r[0]]).map(r => { const t = T[r[0]]; return `<div class="alert" style="border-left-color:${r[3]}"><b>${r[1]}</b><span>When ${r[2]} and the chance is ${Math.round(t.thresholds[0] * 100)}% or more. ${Math.round(t.hit_rate * 100)}% of these alerts were followed by dust within an hour; they reached ${Math.round(t.coverage * 100)}% of such cases.</span></div>`; }).join('') +
        `<p class="note">An alert stays on for at least ${cat.min_hold_steps * cat.step_min} minutes. Model: ${cat.models.join(', ')}.</p>`; } },
    scenarios: { title: 'Scenarios: every alert and what followed', stamp: () => `${cat.storms.length} storms, click a row to open it`, render(b) {
      const rows = [];
      all.forEach(m => { m.episodes.forEach(e => rows.push({ m, o: e.outcome, seg: e.seg, k: e.start, end: e.end, tier: e.tier, peak: e.peak, lead: e.lead_min })); m.misses.forEach(e => rows.push({ m, o: 'miss', seg: e.seg, k: e.k, peak: e.peak })); });
      const names = { all: 'All', hit: 'Storm happened, alert given', false_alarm: 'False alarm', miss: 'Missed', unverifiable: 'Could not be checked' }, count = o => o === 'all' ? rows.length : rows.filter(r => r.o === o).length;
      const bar = el('div', { class: 'seg', style: 'margin-bottom:8px; flex-wrap:wrap' }); Object.keys(names).forEach(o => { const bt = el('button', { class: S.filter === o ? 'on' : '' }, `${names[o]} (${count(o)})`); bt.onclick = () => set({ filter: o }); bar.append(bt); }); b.append(bar);
      const show = rows.filter(r => S.filter === 'all' || r.o === S.filter).sort((a, c2) => c2.peak - a.peak);
      const tb = el('div', { class: 'scroll', style: 'max-height:340px' }, '<table><thead><tr><th>Outcome</th><th>Storm</th><th>Segment</th><th>Alert</th><th>Shown (MST)</th><th>Peak chance</th><th>Notice before dust</th></tr></thead><tbody></tbody></table>');
      const body = tb.querySelector('tbody');
      show.forEach(r => { const tr = el('tr', { class: 'click' }, `<td><span class="tag ${r.o}">${{ hit: 'Hit', false_alarm: 'False alarm', miss: 'Missed', unverifiable: 'Unchecked' }[r.o]}</span></td><td>${day(r.m.t0[r.k])}</td><td>${short(cat.segments[r.seg])}</td><td>${r.o === 'miss' ? 'none' : r.tier === 'new_storm' ? 'Dust possible' : 'Dust nearby'}</td><td>${clock(r.m.t0[r.k])}${r.end != null ? ' to ' + clock(r.m.t0[r.end]) : ''}</td><td>${Math.round(r.peak * 100)}%</td><td>${r.o === 'hit' ? (r.lead > 0 ? r.lead + ' min' : 'dust already present') : r.o === 'miss' ? 'no alert' : '–'}</td>`);
        tr.onclick = () => open(r.m.id, r.k, r.seg); body.append(tr); });
      b.append(tb); b.append(el('p', { class: 'note' }, 'Hit: a station within 50 km reported dust during the alert or within an hour after. False alarm: stations reported and none saw dust. Missed: dust began with no alert in the hour before. Sorted by peak chance, so the most confident false alarms are at the top of that list.')); } },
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
    nowobs: { title: 'Stations along Interstate 10, latest reports', stamp: () => now.at ? `fetched ${clock(now.at)} MST` : 'real time', render(b) {
      if (S.mode !== 'now') return void (b.innerHTML = '<p class="note">Real-time data is fetched only in Now mode.</p>');
      if (!now.obs) return void (b.innerHTML = `<p class="note">${now.error ? 'Station reports could not be loaded.' : 'Loading station reports…'}</p>`);
      b.innerHTML = '<div class="scroll"><table><thead><tr><th>Station</th><th>Report time (MST)</th><th>Visibility</th><th>Wind</th><th>Gust</th><th>Weather</th></tr></thead><tbody>' + now.obs.map(o => o.error ? `<tr><td>${o.name} (${o.id})</td><td colspan="5" class="muted">no report available</td></tr>` :
        `<tr><td>${o.name} (${o.id})</td><td>${o.time ? clock(o.time) + ', ' + DA.ago(o.time) : '–'}</td><td style="color:${o.vis_mi != null && o.vis_mi <= 1 ? C.red : o.vis_mi != null && o.vis_mi <= 3 ? C.amber : C.ink}">${o.vis_mi != null ? o.vis_mi.toFixed(o.vis_mi < 3 ? 1 : 0) + ' mi' : '–'}</td><td>${o.wind_kt != null ? Math.round(o.wind_kt) + ' kt' : '–'}</td><td>${o.gust_kt != null ? Math.round(o.gust_kt) + ' kt' : '–'}</td><td>${o.text || '–'}</td></tr>`).join('') + '</tbody></table></div><p class="note">Visibility of 1 mile or less is shown in red, 3 miles or less in amber. kt = knots.</p>'; } },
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
    c.append(el('span', { class: 'spacer' }));
    const pre = el('select'); pre.append(el('option', { value: '' }, 'Choose a layout')); Object.keys(PRESETS).forEach(n => pre.append(el('option', { value: n }, n))); pre.onchange = () => { if (pre.value) { layout = PRESETS[pre.value].map(a => a.slice()); saveLayout(); } }; lab('Layout', pre);
    const cus = el('button', { type: 'button', class: S.custom ? 'on' : '' }, S.custom ? 'Done' : 'Customize'); cus.onclick = () => set({ custom: !S.custom }); lab('Panels', cus);
    const add = el('button', { type: 'button' }, 'Add panel'); add.onclick = ev => addMenu(ev.currentTarget); lab(' ', add);
    const png = el('button', { type: 'button' }, 'Save picture'); png.onclick = () => snap(false); lab('Export', png);
    const pdf = el('button', { type: 'button' }, 'Save PDF'); pdf.onclick = () => snap(true); lab(' ', pdf);
  }
  function render(light) { renderBar(); if (!light) renderControls(); else { const l = document.querySelector('#controls .grow'); if (l && S.mode === 'replay') l.firstChild.textContent = `Forecast issued: ${clock(st.t0[S.k])} MST`; const wl = document.querySelector('#controls .whatif span'); if (wl) wl.textContent = `What-if threshold: ${Math.round(S.whatIf * 100)}%`; } renderGrid(); DA.store.set('board.state', S); }
  function set(patch, light) { const wasPlaying = S.playing; Object.assign(S, patch); if (S.playing !== wasPlaying) tick(); render(light && !('playing' in patch && S.playing !== wasPlaying)); }
  async function open(id, k, seg) { st = await DA.loadStorm(id); const meta = cat.storms.find(s => s.id === id); Object.assign(S, { storm: id, k: k != null ? k : meta.peak_k, playing: false, mode: 'replay' }); if (seg != null) S.seg = seg; stopNow(); tick(); render(); window.scrollTo({ top: 0 }); }
  function tick() { clearInterval(timer); if (S.playing && S.mode === 'replay') timer = setInterval(() => { S.k = (S.k + S.step) % st.T; const r = document.querySelector('#controls input[type=range]'); if (r) r.value = S.k; render(true); }, 2000); }
  function move(i, d) { const j = i + d; if (j < 0 || j >= layout.length) return; [layout[i], layout[j]] = [layout[j], layout[i]]; saveLayout(); }
  function size(i, d) { layout[i][1] = Math.max(2, Math.min(12, layout[i][1] + d)); saveLayout(); }
  function saveLayout() { DA.store.set('board.layout', layout); renderGrid(); }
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
    now.at = new Date().toISOString();
    try { const r = await fetch(DA.base + 'live/meta.json', { cache: 'no-store' }); if (r.ok) { const m = await r.json(); m.T = m.t0.length; m.id = 'live'; now.live = (Date.now() - new Date(m.t0[m.T - 1]).getTime()) < 40 * 60e3 ? m : null; if (now.live) { st = now.live; S.k = st.T - 1; } } else now.live = null; } catch (e) { now.live = null; }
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
