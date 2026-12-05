/* DustAhead for drivers: a phone application in four sections.
   Home    is dust expected on my stretch of Interstate 10 in the next hour, and what should I do
   Trip    my drive, stop by stop: when I reach each stretch and the chance of dust there at that time
   Map     an interactive map (zoom, drag, tap the road to choose a stretch)
   Alerts  every notification this stretch has received (or would have received on a past storm) and whether dust followed
   The stretch comes from the phone's location (used on the phone only) or from two towns. Two time modes: Now (official
   warnings, station reports and the model's live forecast, refreshed while Now is on) and a past date and time. */
'use strict';
(async () => {
  const { C, el, clock, day, short, LEVEL, levelOf } = DA;
  const cat = await DA.loadCatalog(), app = document.getElementById('app'), nav = document.getElementById('nav'), q = new URLSearchParams(location.search);
  const S = Object.assign({ tab: 'home', mode: 'replay', storm: cat.storms[0].id, k: null, from: 'Phoenix', to: 'Tucson', notify: false, mph: 75, mapLayer: 1, push: false, topic: 'dustahead-' + Array.from(crypto.getRandomValues(new Uint8Array(6)), b => b.toString(36).padStart(2, '0')).join('').slice(0, 10) }, DA.store.get('driver.state', {}), { playing: false, me: null, gps: '', view: null });
  for (const key of ['from', 'to', 'storm', 'tab']) if (q.get(key)) S[key] = q.get(key);
  if (!cat.storms.some(s => s.id === S.storm)) S.storm = cat.storms[0].id;
  if (!cat.towns.includes(S.from)) S.from = 'Phoenix'; if (!cat.towns.includes(S.to)) S.to = 'Tucson';
  let st = await DA.loadStorm(S.storm), timer = null, nowTimer = null, lastLevel = null;
  if (q.get('k')) S.k = +q.get('k'); if (S.k == null || S.k >= st.T) S.k = cat.storms.find(s => s.id === S.storm).peak_k;
  const now = { alerts: null, obs: null, at: null, error: null, live: null };
  const ICON = { home: '<path d="M3 11l9-8 9 8v9a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>', trip: '<circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="6" r="2.5"/><path d="M8.5 18H14a4 4 0 0 0 0-8h-4a4 4 0 0 1 0-8h5.5" fill="none"/>', map: '<path d="M9 4L3 6v14l6-2 6 2 6-2V4l-6 2z M9 4v14 M15 6v14" fill="none"/>', alerts: '<path d="M6 16V11a6 6 0 0 1 12 0v5l2 2H4z M10 20a2 2 0 0 0 4 0" fill="none"/>' };

  const route = () => { const i = cat.towns.indexOf(S.from), j = cat.towns.indexOf(S.to); if (i === j) return [Math.min(i, cat.segments.length - 1)]; return i < j ? Array.from({ length: j - i }, (_, n) => i + n) : Array.from({ length: i - j }, (_, n) => i - 1 - n); };
  const model = () => S.mode === 'replay' ? st : now.live, kOf = m => S.mode === 'replay' ? S.k : m.T - 1;
  const segKm = n => Math.hypot((cat.road[n][0] - cat.road[n + 1][0]) * 93, (cat.road[n][1] - cat.road[n + 1][1]) * 111);
  function worst(m, k, segs) { let w = null; for (const a of m.alerts[k]) { if (!segs.includes(cat.segments.indexOf(a.segment))) continue; if (!w || LEVEL[levelOf(a)].rank > LEVEL[levelOf(w)].rank || (LEVEL[levelOf(a)].rank === LEVEL[levelOf(w)].rank && a.lead_min < w.lead_min)) w = a; } return w; }
  function outcome(m, n, k) { if (S.mode !== 'replay') return ''; const e = DA.verify(m, 50).eps.find(e => e.seg === n && e.start <= k && e.end >= k); return !e ? '' : e.outcome === 'hit' ? (e.lead_min > 0 ? `Dust followed ${e.lead_min} minutes later.` : 'Dust was already there.') : e.outcome === 'false_alarm' ? 'No dust followed.' : 'No station nearby to check.'; }
  const card = (title, html) => { const c = el('div', { class: 'card' }); if (title) c.append(el('h2', {}, title)); if (html != null) c.insertAdjacentHTML('beforeend', html); app.append(c); return c; };
  const field = (label, node) => { const f = el(/^(SELECT|INPUT)$/.test(node.tagName) ? 'label' : 'div', { class: 'field' }); f.append(el('span', {}, label)); f.append(node); return f; };
  const townSelect = key => { const sel = el('select'); cat.towns.forEach(tn => sel.append(el('option', Object.assign({ value: tn }, tn === S[key] ? { selected: '' } : {}), tn))); sel.onchange = () => { S[key] = sel.value; S.gps = ''; S.me = null; lastLevel = null; render(); }; return sel; };

  function timeCard() {                                   // Now, or a past date and time
    const c = card('When'), seg = el('div', { class: 'seg wide', style: 'display:grid; grid-template-columns:1fr 1fr; margin-bottom:10px' });
    [['now', 'Now'], ['replay', 'Past storm']].forEach(([v, tx]) => { const b = el('button', { type: 'button', class: S.mode === v ? 'on' : '' }, tx); b.onclick = () => setMode(v); seg.append(b); }); c.append(seg);
    if (S.mode === 'replay') {
      const sel = el('select'); cat.storms.forEach(s => sel.append(el('option', Object.assign({ value: s.id }, s.id === S.storm ? { selected: '' } : {}), `${day(s.start)}: ${s.title}`))); sel.onchange = () => open(sel.value); c.append(field('Date', sel));
      const rng = el('input', { type: 'range', min: 0, max: st.T - 1, value: S.k }); rng.oninput = () => { S.k = +rng.value; S.playing = false; tick(); render(); }; c.append(field(`Time: ${clock(st.t0[S.k])} MST (${clock(st.t0[0])} to ${clock(st.t0[st.T - 1])})`, rng));
      const play = el('button', { type: 'button', class: 'wide' + (S.playing ? ' on' : '') }, S.playing ? 'Pause' : 'Play the storm'); play.onclick = () => { S.playing = !S.playing; tick(); render(); }; c.append(play);
      c.append(el('p', { class: 'note' }, st.note));
    } else c.append(el('p', { class: 'note', style: 'margin:0' }, now.live ? `Live forecast issued ${clock(now.live.t0[now.live.T - 1])} MST (${DA.ago(now.live.t0[now.live.T - 1])}). Official data fetched ${now.at ? clock(now.at) : 'now'} MST. Refreshes every 5 minutes.` : 'The forecast model is not publishing right now. Official warnings and station reports are live.'));
  }

  const TABS = {
    home(m, k, segs) {
      const w = m ? worst(m, k, segs) : null, level = m ? levelOf(w) : 'clear', t = m ? m.t0[k] : null, where = w ? short(w.segment) : `${S.from} to ${S.to}`;
      const hero = el('div', { class: 'hero ' + (m ? level : 'off'), role: 'status' });
      hero.innerHTML = m ? `<div class="where">Interstate 10, ${where}</div><div class="msg">${DA.headline(w)}</div><p class="do">${DA.advice(level)}</p>` +
        '<div class="chips">' + cat.leads.map((l, i) => `<div class="chip"><b>${Math.max(...segs.map(n => m.road_p[k][i][n]))}%</b><span>by ${clock(t, l)}</span></div>`).join('') + '</div>' +
        `<div class="meta">${w && DA.odds(w) ? DA.odds(w) + ' ' : ''}Forecast issued ${clock(t)} MST, ${day(t)}.${w ? ' ' + outcome(m, cat.segments.indexOf(w.segment), k) : ''}</div>` :
        `<div class="where">Interstate 10, ${where}</div><div class="msg" style="font-size:24px">No live forecast right now</div><p class="do">Official warnings and station reports below are live. Choose a past storm to see how the alerts work.</p>`;
      app.append(hero);
      const c = card('My stretch'), two = el('div', { class: 'two' }); two.append(field('From', townSelect('from'))); two.append(field('To', townSelect('to'))); c.append(two);
      const gps = el('button', { type: 'button', class: 'wide' }, 'Use my location'); gps.onclick = locate; c.append(gps);
      c.append(el('p', { class: 'note' }, S.gps || 'Your location is used on this phone only, to pick the nearest stretch. It is not sent anywhere.'));
      timeCard();
      if (m) { const s = card('The whole road, west to east'), strip = el('div', { style: 'display:flex; gap:2px' }); DA.segState(m, k).forEach(sg => { const d = el('button', { type: 'button', title: short(sg.segment), 'aria-label': short(sg.segment), style: `flex:1; min-height:30px; padding:0; border:0; border-radius:4px; background:${sg.alert ? LEVEL[levelOf(sg.alert)].colour : '#4D3A28'}; ${segs.includes(sg.n) ? 'outline:2px solid ' + C.blue + '; outline-offset:1px' : ''}` }); d.onclick = () => { S.from = cat.towns[sg.n]; S.to = cat.towns[sg.n + 1]; lastLevel = null; render(); }; strip.append(d); }); s.append(strip);
        s.append(el('p', { class: 'note', style: 'display:flex; justify-content:space-between' }, '<span>California</span><span>Phoenix</span><span>Tucson</span><span>Lordsburg</span><span>El Paso</span>')); s.append(el('p', { class: 'note' }, 'Tap a block to choose that stretch. Red: dust reported nearby. Amber: a new storm is possible. Blue outline: your stretch.')); }
      if (S.mode === 'now') { const d = (now.alerts || []).filter(a => a.dust); card('Official warnings', now.error ? `<p class="note">The National Weather Service could not be reached (${now.error}).</p>` : !now.alerts ? '<p class="note">Loading…</p>' : d.length ? d.map(a => `<div class="alert" style="border-left-color:${C.red}"><b>${a.event}</b><span>${a.areaDesc}. Until ${a.ends ? clock(a.ends) + ' MST' : 'further notice'}.</span></div>`).join('') : `<div class="alert" style="border-left-color:${C.green}"><b>No dust warning or advisory in force</b><span>Arizona and New Mexico, National Weather Service, ${clock(now.at)} MST.</span></div>`);
        if (now.obs) { const a = cat.road[segs[0]], near = now.obs.filter(o => !o.error && o.lon != null).map(o => Object.assign({ d: Math.hypot((o.lon - a[0]) * 93, (o.lat - a[1]) * 111) }, o)).sort((x, y) => x.d - y.d).slice(0, 3);
          card('Weather near you, latest reports', '<div class="chips" style="margin-top:0">' + near.map(o => `<div class="chip" style="background:var(--deep)"><b>${o.vis_mi != null ? o.vis_mi.toFixed(o.vis_mi < 3 ? 1 : 0) + ' mi' : '–'}</b><span>${o.name}<br>${o.temp_f != null ? Math.round(o.temp_f) + '°F, ' : ''}wind ${o.wind_kt != null ? Math.round(o.wind_kt * 1.151) : '–'} mph<br>${o.time ? DA.ago(o.time) : ''}</span></div>`).join('') + '</div><p class="note">The large figure is visibility in miles.</p>'); } }
      if (m) { const key = S.mode + S.storm + segs.join(','); if (lastLevel && lastLevel.key === key) { if (LEVEL[level].rank > LEVEL[lastLevel.level].rank) alertOut(w, where); else if (level === 'clear' && lastLevel.level !== 'clear') alertOut(null, `${S.from} to ${S.to}`, 'clear'); } lastLevel = { key, level }; }
    },
    trip(m, k, segs) {
      const c = card('My drive'), two = el('div', { class: 'two' }); two.append(field('From', townSelect('from'))); two.append(field('To', townSelect('to'))); c.append(two);
      const sp = el('select'); [55, 65, 75].forEach(v => sp.append(el('option', Object.assign({ value: v }, v === S.mph ? { selected: '' } : {}), `${v} mph`))); sp.onchange = () => { S.mph = +sp.value; render(); }; c.append(field('Driving speed', sp));
      const total = segs.reduce((a, n) => a + segKm(n), 0) / 1.609, t0 = m ? m.t0[k] : new Date().toISOString();
      c.append(el('p', { class: 'note', style: 'margin:0' }, `${Math.round(total)} miles, about ${Math.round(total / S.mph * 60)} minutes. Leaving at ${clock(t0)} MST${S.mode === 'replay' ? ' on ' + day(t0) : ''}.`));
      if (!m) return void card(null, '<p class="note" style="margin:0">The forecast model is not publishing right now, so the drive cannot be checked stop by stop. Choose a past storm in Home to try it.</p>');
      const list = card('Stop by stop'); let miles = 0, risky = 0;
      segs.forEach(n => { const eta = (miles + segKm(n) / 1.609 / 2) / S.mph * 60; miles += segKm(n) / 1.609; const li = cat.leads.findIndex(l => l >= eta), inRange = li >= 0, p = inRange ? m.road_p[k][li][n] : null, a = m.alerts[k].find(a => cat.segments.indexOf(a.segment) === n);
        const lv = inRange && a && a.lead_min <= cat.leads[li] ? levelOf(a) : 'clear'; if (lv !== 'clear') risky++;
        const k2 = k + Math.round(eta / cat.step_min), later = S.mode === 'replay' && k2 < m.T ? (DA.nearDust(m, 50)[k2][n] === 1 ? 'Dust was reported there when you arrived.' : m.alerts[k2].some(a2 => cat.segments.indexOf(a2.segment) === n) ? 'An alert was in force when you arrived.' : 'No dust reported when you arrived.') : '';
        list.insertAdjacentHTML('beforeend', `<div class="stop"><div class="eta">${clock(t0, eta)}<small>+${Math.round(eta)} min</small></div><div class="pin" style="background:${LEVEL[lv].colour}"></div><div class="name">${short(cat.segments[n])}<small>${inRange ? (lv === 'clear' ? 'No alert for your arrival time.' : LEVEL[lv].name + ' by the time you arrive.') : 'More than an hour away: beyond the forecast.'} ${later}</small></div><div class="pc">${p != null ? p + '%' : '–'}</div></div>`); });
      list.querySelector('h2').insertAdjacentHTML('afterend', `<p class="note" style="margin:0 0 6px 0">${risky ? `${risky} stretch${risky === 1 ? '' : 'es'} of your drive ${risky === 1 ? 'has' : 'have'} an alert for the time you would arrive.` : 'No alert on your drive for the first hour.'} The percentage is the chance of dust at your arrival time, from the forecast issued when you leave. The forecast reaches one hour ahead.</p>`);
    },
    map(m, k, segs) {
      if (!m) return void card('Map', '<p class="note" style="margin:0">The map needs a forecast. Choose a past storm in Home.</p>');
      const c = card(`Map, ${S.mapLayer === 3 ? 'satellite at ' + clock(m.t0[k]) : 'chance of dust by ' + clock(m.t0[k], cat.leads[S.mapLayer])} MST`), seg = el('div', { class: 'seg wide', style: 'display:grid; grid-template-columns:repeat(4,1fr); margin-bottom:10px' });
      cat.leads.map((l, i) => [i, `${l} min`]).concat([[3, 'Satellite']]).forEach(([v, tx]) => { const b = el('button', { type: 'button', class: S.mapLayer === v ? 'on' : '' }, tx); b.onclick = () => { S.mapLayer = v; render(); }; seg.append(b); }); c.append(seg);
      const wrap = el('div', { class: 'mapwrap' }), cv = el('canvas'), btns = el('div', { class: 'mapbtns' }), g = cat.grid, home = () => { const pts = cat.road.slice(segs.reduce((a, n) => Math.min(a, n), 99), segs.reduce((a, n) => Math.max(a, n), 0) + 2), xs = pts.map(p => p[0]), ys = pts.map(p => p[1]), half = Math.max(Math.max(...xs) - Math.min(...xs), 1.2) / 2 + 0.6, cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2; return [cx - half, cx + half, cy - half / 1.1 * 0.9, cy + half / 1.1 * 0.9]; };
      const draw = () => DA.drawMap(cv, m, k, { layer: S.mapLayer === 3 ? 'satellite' : 'chance', li: Math.min(S.mapLayer, 2), mine: segs.slice().sort((a, b) => a - b), view: S.view || home(), me: S.me, aspect: 1.0, labels: true, focus: false });
      const zoom = f => { const v = S.view || home(), cx = (v[0] + v[1]) / 2, cy = (v[2] + v[3]) / 2, hw = Math.max(0.3, Math.min(8, (v[1] - v[0]) / 2 * f)), hh = hw * (v[3] - v[2]) / (v[1] - v[0]); S.view = [cx - hw, cx + hw, cy - hh, cy + hh]; draw(); };
      [['+', () => zoom(0.65), 'Zoom in'], ['−', () => zoom(1 / 0.65), 'Zoom out'], ['◎', () => { S.view = null; draw(); }, 'Centre on my stretch'], ['⤢', () => { S.view = [g.lon_min, g.lon_max, g.lat_min - 2, g.lat_max + 2]; draw(); }, 'Whole road']].forEach(([tx, f, label]) => { const b = el('button', { type: 'button', 'aria-label': label, title: label }, tx); b.onclick = f; btns.append(b); });
      wrap.append(cv); wrap.append(btns); c.append(wrap); requestAnimationFrame(draw);
      let drag = null; cv.onpointerdown = ev => { drag = { x: ev.clientX, y: ev.clientY, v: cv._geo.ext.slice(), moved: false }; cv.setPointerCapture(ev.pointerId); };
      cv.onpointermove = ev => { if (!drag) return; const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 5) drag.moved = true; if (drag.moved) { const gq = cv._geo, kx = (drag.v[1] - drag.v[0]) / gq.w, ky = (drag.v[3] - drag.v[2]) / gq.h; S.view = [drag.v[0] - dx * kx, drag.v[1] - dx * kx, drag.v[2] + dy * ky, drag.v[3] + dy * ky]; draw(); } };
      cv.onpointerup = ev => { const was = drag; drag = null; if (!was || was.moved) return; const gq = cv._geo, r = cv.getBoundingClientRect(), lon = gq.ext[0] + (ev.clientX - r.left) / gq.w * (gq.ext[1] - gq.ext[0]), lat = gq.ext[3] - (ev.clientY - r.top) / gq.h * (gq.ext[3] - gq.ext[2]), n = DA.nearestSegment(lon, lat); if (n.km < 25) { S.from = cat.towns[n.n]; S.to = cat.towns[n.n + 1]; S.view = null; lastLevel = null; toast(`Your stretch is now ${S.from} to ${S.to}.`); render(); } };
      cv.onwheel = ev => { ev.preventDefault(); zoom(ev.deltaY < 0 ? 0.8 : 1.25); };
      c.append(el('p', { class: 'note' }, 'Drag to move, use the buttons to zoom, tap the road to choose a stretch. Shading: chance of dust. Red dots: stations reporting dust. White dots: the ends of your stretch.' + (S.me ? ' Blue dot: you.' : '')));
      const s2 = card('Your stretch through the day'), c2 = el('canvas'); s2.append(c2); requestAnimationFrame(() => DA.drawSeries(c2, m, k, segs, { height: 220 })); s2.append(el('p', { class: 'note' }, 'Lines: chance of dust 15, 30 and 60 minutes ahead. Amber bands: an alert was shown. Red ticks: a station within 50 km reported dust.'));
    },
    alerts(m, k, segs) {
      const pc = card('Push notifications to the lock screen');
      pc.insertAdjacentHTML('beforeend', `<p class="note" style="margin:0 0 10px 0">These arrive even when DustAhead is closed. They are delivered by the free ntfy app.</p><ol style="margin:0 0 10px 0; padding-left:20px; line-height:1.6"><li>Install the <b>ntfy</b> app from the App Store or Google Play.</li><li>In ntfy, tap + and subscribe to this topic:<br><b style="font-size:16px; user-select:all">${S.topic}</b></li><li>Switch on push below, then send a test.</li></ol>`);
      const sub = el('a', { href: `ntfy://ntfy.sh/${S.topic}`, class: 'wide', style: 'display:block; text-align:center; padding:11px; border:1px solid var(--rule); border-radius:12px; margin-bottom:8px; text-decoration:none' }, 'Open ntfy and subscribe'); pc.append(sub);
      const cp = el('button', { type: 'button', class: 'wide ghost', style: 'margin-bottom:8px' }, 'Copy the topic name'); cp.onclick = async () => { try { await navigator.clipboard.writeText(S.topic); toast('Topic name copied.'); } catch (e) { toast('Copy it by hand: ' + S.topic); } }; pc.append(cp);
      const pb = el('button', { type: 'button', class: 'wide' + (S.push ? ' on' : '') }, S.push ? 'Push is on for my stretch' : 'Switch on push for my stretch'); pb.onclick = () => { S.push = !S.push; render(); }; pc.append(pb);
      const pt = el('button', { type: 'button', class: 'wide ghost', style: 'margin-top:8px' }, 'Send a test push'); pt.onclick = async () => { pt.textContent = 'Sending\u2026'; const ok = await push({ level: 'test', title: 'DustAhead is connected', lines: [`Interstate 10, ${S.from} to ${S.to}`, 'Push notifications are working on this phone.', 'This is a test, not an alert.'] }); toast(ok ? 'Test push sent. It should reach the ntfy app within a few seconds.' : 'The test could not be sent. Check the connection.'); pt.textContent = 'Send a test push'; }; pc.append(pt);
      pc.append(el('p', { class: 'note' }, `With push on, every new alert on your stretch is sent to your phone: in Now mode when the live forecast raises one, and while a past storm plays (marked \u201cReplay\u201d, so it cannot be mistaken for a current alert). The topic name is private to this phone; anyone who knows it could read the messages.`));
      const perm = typeof Notification === 'undefined' ? 'unsupported' : Notification.permission, c = card('Notifications inside the app');
      const nb = el('button', { type: 'button', class: 'wide' + (S.notify && perm === 'granted' ? ' on' : '') }, S.notify && perm === 'granted' ? 'Notifications are on' : 'Turn on notifications');
      nb.onclick = async () => { if (perm === 'unsupported') return toast('This browser does not support notifications.'); const p = await Notification.requestPermission(); S.notify = p === 'granted'; if (S.notify) notify({ level: 'test', title: 'DustAhead notifications are on', lines: [`Interstate 10, ${S.from} to ${S.to}`, 'You will be told when an alert switches on for this stretch.'] }); else toast('Notifications were not allowed in the browser settings.'); render(); }; c.append(nb);
      const tb = el('button', { type: 'button', class: 'wide ghost', style: 'margin-top:8px' }, 'Send me a test alert'); tb.onclick = () => { const n = { level: 'possible', title: 'Test: dust possible in about 30 min', lines: [`Interstate 10, ${S.from} to ${S.to}`, '45% chance by ' + clock(new Date().toISOString(), 30) + ' MST', 'No dust reported yet. Stay alert and be ready to slow down and pull off.', 'This is a test, not an alert.'] }; toast(null, n); DA.beep(); if (S.notify) notify(n); if (S.push) push(n); }; c.append(tb);
      c.append(el('p', { class: 'note' }, 'While this page is open you get a notification, a banner and a tone for every new alert on your stretch, in Now mode and while a past storm plays.'));
      if (m) { const log = DA.eventLog(m, k, segs).filter(r => r.kind !== 'off'), t = m.t0[k];
        card(S.mode === 'replay' ? `What you would have received by ${clock(t)} MST` : 'Sent in this run', log.length ? '<div class="log">' + log.map(r => `<div><b>${clock(m.t0[r.k])}</b><span class="dot" style="background:${LEVEL[r.level].colour}"></span>${r.text}${r.a ? ' <span class="muted">' + outcome(m, cat.segments.indexOf(r.a.segment), r.k) + '</span>' : ''}</div>`).join('') + '</div>' : `<p class="note" style="margin:0">No notification for ${S.from} to ${S.to} ${S.mode === 'replay' ? 'by this time' : 'so far'}.</p>`);
        const sc = DA.episodeScores([{ eps: DA.verify(m, 50).eps.filter(e => segs.includes(e.seg)), misses: DA.verify(m, 50).misses.filter(e => segs.includes(e.seg)) }]);
        if (S.mode === 'replay') card('On this stretch, this storm', `<div class="chips" style="margin-top:0"><div class="chip" style="background:var(--deep)"><b>${sc.hits}</b><span>alerts followed by dust</span></div><div class="chip" style="background:var(--deep)"><b>${sc.false_alarms}</b><span>false alarms</span></div><div class="chip" style="background:var(--deep)"><b>${sc.misses}</b><span>dust with no alert</span></div></div>` + (sc.median_lead != null ? `<p class="note">Typical notice before the dust: ${sc.median_lead} minutes.</p>` : '')); }
      if (!(window.matchMedia('(display-mode: standalone)').matches || navigator.standalone)) card('Install DustAhead on this phone', '<p class="note" style="margin:0">iPhone: open this page in Safari, tap the Share button, then \u201cAdd to Home Screen\u201d. Android: open the browser menu and choose \u201cInstall app\u201d or \u201cAdd to Home screen\u201d. It then opens full screen from its own icon.</p>');
      card('Shared road topics', '<p class="note" style="margin:0">The live forecast can also publish to one public topic per stretch of road, for anyone to follow: ' + segs.slice().sort((a, b) => a - b).map(n => `<a href="https://ntfy.sh/dustahead-i10-${String(n + 1).padStart(2, '0')}">dustahead-i10-${String(n + 1).padStart(2, '0')}</a>`).join(', ') + '. Set notifications up before you drive, never while driving.</p>');
    },
  };

  function render() {
    const m = model(), k = m ? kOf(m) : 0, segs = route(), w = m ? worst(m, k, segs) : null;
    app.innerHTML = '';
    app.append(el('div', { class: 'top' }, `<span class="brand">DustAhead</span><span class="pill"><span class="dot ${S.mode === 'now' ? 'live' : 'replay'}" style="margin:0"></span>${S.mode === 'now' ? 'Now, ' + clock(new Date().toISOString()) : clock(st.t0[S.k]) + ', ' + day(st.t0[S.k])}</span>`));
    TABS[S.tab] ? TABS[S.tab](m, k, segs) : TABS.home(m, k, segs);
    if (S.tab !== 'home' && m) { const level = levelOf(w), key = S.mode + S.storm + segs.join(','); if (lastLevel && lastLevel.key === key) { if (LEVEL[level].rank > LEVEL[lastLevel.level].rank) alertOut(w, short(w.segment)); else if (level === 'clear' && lastLevel.level !== 'clear') alertOut(null, `${S.from} to ${S.to}`, 'clear'); } lastLevel = { key, level }; }
    app.append(el('p', { class: 'note', style: 'padding:4px 4px 0 4px' }, DA.DISCLAIMER + ' Reliability figures were measured on the 2025 dust storms, on storms the model had not trained on. MST = Mountain Standard Time (Arizona).'));
    nav.innerHTML = ''; const n = m ? DA.eventLog(m, k, segs).filter(r => r.kind !== 'off').length : 0;
    [['home', 'Home'], ['trip', 'Trip'], ['map', 'Map'], ['alerts', 'Alerts']].forEach(([id, tx]) => { const b = el('button', { type: 'button', class: S.tab === id ? 'on' : '', 'aria-current': S.tab === id ? 'page' : 'false' }, `<svg viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">${ICON[id]}</svg><span>${tx}${id === 'alerts' && n ? `<span class="badge">${n}</span>` : ''}</span>`); b.onclick = () => { S.tab = id; S.view = null; render(); window.scrollTo(0, 0); }; nav.append(b); });
    DA.store.set('driver.state', { tab: S.tab, mode: S.mode, storm: S.storm, k: S.k, from: S.from, to: S.to, notify: S.notify, mph: S.mph, mapLayer: S.mapLayer, push: S.push, topic: S.topic });
    history.replaceState(null, '', `?tab=${S.tab}&from=${encodeURIComponent(S.from)}&to=${encodeURIComponent(S.to)}` + (S.mode === 'replay' ? `&storm=${S.storm}&k=${S.k}` : ''));
  }
  /* One alert, three places: the banner inside the app, the system notification, and the lock-screen push. All three
     carry the same four facts in the same order: what and when, where, what to do, how reliable. */
  function compose(w, where, kind) {
    const m = model(), k = m ? kOf(m) : 0, replay = S.mode === 'replay', lv = kind || levelOf(w), segs = route();
    if (lv === 'clear') return { level: 'clear', title: (replay ? 'Replay: ' : '') + 'All clear on your stretch', lines: [`Interstate 10, ${where}`, 'The alert has ended. Conditions can change quickly, so check again before a long stretch.'].concat(replay ? [`Replay of ${day(st.t0[S.k])}, not a current alert.`] : []) };
    const li = Math.max(0, cat.leads.findIndex(l => l >= w.lead_min)), p = m ? Math.max(...segs.map(n => m.road_p[k][li][n])) : Math.round(w.p_max * 100);
    const act = lv === 'nearby' ? 'Slow down now. If you cannot see, pull fully off the road, lights off, foot off the brake.' : 'No dust reported yet. Stay alert and be ready to slow down and pull off.';
    return { level: lv, time: clock(m ? m.t0[k] : new Date().toISOString()), title: (replay ? 'Replay: ' : '') + (lv === 'nearby' ? (w.lead_min <= 15 ? 'Dust on your stretch now' : `Dust reaching you in about ${w.lead_min} min`) : `Dust possible in about ${w.lead_min} min`),
      lines: [`Interstate 10, ${where}`, `${p}% chance by ${clock(m ? m.t0[k] : new Date().toISOString(), w.lead_min)} MST`, act, DA.odds(w)].filter(Boolean).concat(replay ? [`Replay of ${day(st.t0[S.k])}, not a current alert.`] : []) };
  }
  function toast(t, n) {                                  // t: plain text, or with n (from compose) a full alert banner
    const e = document.getElementById('toast'), col = n ? ({ nearby: C.red, possible: C.amber, clear: C.green })[n.level] : C.amber;
    e.style.cssText = `display:block; position:fixed; left:50%; transform:translateX(-50%); top:calc(10px + env(safe-area-inset-top)); z-index:60; width:min(92vw, 480px); background:#0F0B08; border:1px solid ${col}; border-left:6px solid ${col}; border-radius:14px; padding:12px 14px; box-shadow:0 10px 30px rgba(0,0,0,.55); font-weight:400; line-height:1.35`;
    e.innerHTML = n ? `<div style="display:flex; justify-content:space-between; gap:10px; align-items:baseline"><b style="font-family:'Space Grotesk',Arial,sans-serif; font-size:17px; color:${col}">${n.title}</b><span class="small muted" style="white-space:nowrap">${n.time || ''}</span></div><div style="font-size:14px; margin-top:4px">${n.lines[0]}</div><div class="small" style="margin-top:2px">${n.lines.slice(1, 3).join(' ')}</div><div class="small muted" style="margin-top:4px">${n.lines.slice(3).join(' ')}</div>` : `<span style="font-weight:600">${t}</span>`;
    e.onclick = () => e.style.display = 'none'; clearTimeout(toast.t); toast.t = setTimeout(() => e.style.display = 'none', n ? 12000 : 5000);
  }
  function notify(n) { if (typeof Notification === 'undefined' || Notification.permission !== 'granted') return;
    const opt = { body: n.lines.join('\n'), tag: 'dustahead-' + route().join('-'), renotify: true, icon: 'icon-192.png', badge: 'icon-192.png', requireInteraction: n.level === 'nearby', vibrate: n.level === 'nearby' ? [300, 120, 300, 120, 300] : [200, 100, 200], timestamp: Date.now() };
    const page = () => { try { new Notification(n.title, opt); } catch (e) { /* this browser only allows notifications from an installed app */ } };
    if (navigator.serviceWorker && navigator.serviceWorker.controller) navigator.serviceWorker.ready.then(r => r.showNotification(n.title, opt)).catch(page); else page(); }
  /* A real push to the lock screen, through the free ntfy service: this phone publishes to its own private topic and
     the ntfy app, subscribed to that topic, shows the notification even when DustAhead is closed. The symbol in front
     of the title, the urgency, and the two buttons under the message are set here. */
  async function push(n) { const pub = location.protocol === 'https:', home = location.origin + location.pathname + '?tab=home&from=' + encodeURIComponent(S.from) + '&to=' + encodeURIComponent(S.to);
    const msg = { topic: S.topic, title: n.title, message: n.lines.join('\n'), tags: [{ nearby: 'rotating_light', possible: 'warning', clear: 'white_check_mark', test: 'bell' }[n.level]], priority: { nearby: 5, possible: 4, clear: 2, test: 3 }[n.level], click: home,
      actions: [{ action: 'view', label: 'Open DustAhead', url: home, clear: true }, { action: 'view', label: 'Official warnings', url: 'https://www.weather.gov/' }] };
    if (pub) msg.icon = new URL('icon-192.png', location.href).href;
    try { return (await fetch('https://ntfy.sh/', { method: 'POST', body: JSON.stringify(msg) })).ok; } catch (e) { return false; } }
  function alertOut(w, where, kind) { const n = compose(w, where, kind); toast(null, n); if (n.level !== 'clear') DA.beep(); if (S.notify) notify(n); if (S.push) push(n); }
  function tick() { clearInterval(timer); if (S.playing && S.mode === 'replay') timer = setInterval(() => { S.k = (S.k + 1) % st.T; if (S.k === 0) lastLevel = null; render(); }, 1500); }
  async function open(id) { st = await DA.loadStorm(id); S.storm = id; S.k = cat.storms.find(s => s.id === id).peak_k; S.playing = false; lastLevel = null; tick(); render(); }
  function locate() {
    if (!navigator.geolocation) return toast('This browser cannot give a location.');
    S.gps = 'Finding your location…'; render();
    navigator.geolocation.getCurrentPosition(pos => { const { longitude: lon, latitude: lat } = pos.coords, n = DA.nearestSegment(lon, lat); S.me = [lon, lat];
      if (n.km > 150) { S.gps = `You are about ${Math.round(n.km / 1.609)} miles from Interstate 10 in Arizona and New Mexico, so your location was not used. Choose a stretch by town.`; S.me = null; }
      else { S.from = cat.towns[n.n]; S.to = cat.towns[n.n + 1]; S.gps = `You are ${n.km < 2 ? 'on' : 'about ' + Math.round(n.km / 1.609) + ' miles from'} Interstate 10, between ${S.from} and ${S.to}. Found at ${clock(new Date(pos.timestamp).toISOString())} MST, accurate to about ${Math.round(pos.coords.accuracy)} m.`; lastLevel = null; }
      render(); }, err => { S.gps = err.code === 1 ? 'Location was not allowed. Choose your stretch by town, or allow location for this page in the browser settings.' : 'Your location could not be found. Choose your stretch by town.'; render(); }, { enableHighAccuracy: true, timeout: 15000, maximumAge: 60000 });
  }
  async function refreshNow() {
    try { const [a, o] = await Promise.all([DA.nwsAlerts(), DA.nwsObs()]); now.alerts = a; now.obs = o; now.error = null; } catch (e) { now.error = e.message || 'network error'; }
    now.at = new Date().toISOString();
    try { const r = await fetch(DA.base + 'live/meta.json', { cache: 'no-store' }); if (r.ok) { const m = await r.json(); m.T = m.t0.length; m.id = 'live'; now.live = (Date.now() - new Date(m.t0[m.T - 1]).getTime()) < 40 * 60e3 ? m : null; } else now.live = null; } catch (e) { now.live = null; }
    if (S.mode === 'now') render();
  }
  function setMode(v) { if (v === S.mode) return; S.mode = v; S.playing = false; lastLevel = null; tick(); clearInterval(nowTimer); if (v === 'now') { refreshNow(); nowTimer = setInterval(refreshNow, 5 * 60e3); } render(); }
  let rz, lastW = window.innerWidth; window.addEventListener('resize', () => { if (window.innerWidth === lastW) return; lastW = window.innerWidth; clearTimeout(rz); rz = setTimeout(render, 250); });
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
  if (S.mode === 'now') { S.mode = 'replay'; setMode('now'); } else render();
})().catch(e => { document.getElementById('app').innerHTML = `<p style="padding:20px">The page could not start: ${e.message}.</p>`; console.error(e); });
