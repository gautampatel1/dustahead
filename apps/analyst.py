"""DustAhead monitoring board: one screen for the Interstate 10 dust forecast.

    streamlit run apps/analyst.py

Reads forecast packs (dustahead/app/pack.py): the live feed when one is connected, or a replay of a past storm.
Layout, built for a wall screen or a projector:
  top bar      what is in view, every relevant time (issued, universal, valid window, next update), feed state
  controls     source, forecast time, play, step, minutes ahead, main map layer, road segment, what-if threshold
  tiles        the situation in six numbers
  row 1        interactive main map | six image panels (satellite at issue and at the valid time, ground, the three
               forecasts) | alerts in force and the alert log
  row 2        two film strips: the satellite over the last hour, and the last six forecasts
  row 3        corridor timeline | one segment in detail | verification and station counts
Every panel carries its own timestamp. On the live feed the board reloads every minute; a replay plays like a recording.
"""
import numpy as np
import streamlit as st

import common as C

st.set_page_config(page_title="DustAhead monitoring board", page_icon="🛣️", layout="wide", initial_sidebar_state="collapsed")
C.css()

live, live_msg = C.load_live()
replays = C.replay_packs()
if live is None and not replays:
    st.title("DustAhead monitoring board")
    st.error("No forecast data found. Build replay packs with scripts/35_build_replay_packs.py. " + live_msg)
    st.stop()
options = (["Live"] if live is not None else []) + [str(p) for p in replays]
labels = {"Live": "Live feed"} | {str(p): C.load_pack(p).meta["title"] for p in replays}

ctl = st.columns([1.9, 3.2, 0.8, 1.0, 1.3, 1.9, 1.9, 1.5])
src = ctl[0].selectbox("Source", options, format_func=labels.get)
is_live = src == "Live"
base = live if is_live else C.load_pack(replays[[str(p) for p in replays].index(src)])
if st.session_state.get("src_seen") != src:                       # new source: start where the storm is under way
    st.session_state.update(src_seen=src, k=len(base) - 1 if is_live else min(18, len(base) - 1), playing=False)
if not is_live:
    # `k` is the forecast in view. While playing, the board moves it, so the slider cannot own that key (Streamlit
    # forbids changing a widget's key after the widget exists): the slider has its own key and is synced here.
    st.session_state["k_slider"] = min(st.session_state["k"], len(base) - 1)
    ctl[1].select_slider("Forecast issued (Arizona time)", options=list(range(len(base))), key="k_slider", format_func=lambda t: C.clock(base.t0(t)),
                         on_change=lambda: st.session_state.update(k=st.session_state["k_slider"], playing=False))
    if ctl[2].button("Pause" if st.session_state["playing"] else "Play", use_container_width=True, help="Step through the storm every two seconds."):
        st.session_state["playing"] = not st.session_state["playing"]
        st.rerun()
    jump = ctl[3].selectbox("Play step", [1, 3, 6], format_func=lambda v: f"{v * base.meta.get('step_min', 10)} min")
else:
    ctl[1].markdown(f'<p class="da-note" style="padding-top:1.7rem">{live_msg} The board reloads the feed every minute.</p>', unsafe_allow_html=True)
    jump = 1
lead = ctl[4].radio("Minutes ahead", base.leads, index=min(1, len(base.leads) - 1), horizontal=True)
layer = ctl[5].radio("Main map layer", ["Chance", "Satellite", "Ground"], horizontal=True,
                     help="Chance = chance of dust at the chosen minutes ahead. Satellite = Dust RGB (red-green-blue) composite: pink is dust, "
                          "orange or brown is thick cloud. Ground = where the surface can release dust (blue).")
seg_pick = ctl[6].selectbox("Road segment", ["Highest chance"] + list(range(len(base.segments))),
                            format_func=lambda v: v if isinstance(v, str) else C.short(base.segments[v]))
what_if = ctl[7].slider("What-if threshold", 0.1, 0.9, 0.5, 0.05, format="%.2f",
                        help="Counts the road segments whose chance is at or above this value, whatever the alert rules say.")
li = base.leads.index(lead)


@st.fragment(run_every=(60 if is_live else 2 if st.session_state.get("playing") else None))
def board():
    pack = base
    if is_live:
        fresh, msg = C.load_live()
        pack = fresh or pack
        k = len(pack) - 1
    else:
        if st.session_state["playing"]:
            st.session_state["k"] = (st.session_state["k"] + jump) % len(pack)
        k = min(st.session_state["k"], len(pack) - 1)
    n = len(pack)
    stale = is_live and C.live_age_min(pack) > C.STALE_MIN
    C.header("DustAhead monitoring board", pack, k, is_live, stale, live_msg)
    if stale:
        st.error(live_msg)
    alerts = pack.verify(k) if not is_live else [dict(a, verified=None) for a in pack.alerts(k)]
    xy, now, _ = pack.stations(k)
    rp = pack.road_p(k)
    first = next((t for t in range(k + 1) if pack.alerts(t)), None)
    C.facts([(f"{len(alerts)} of {len(pack.segments)}", "road segments under alert", bool(alerts)),
             (str(sum(a.get("tier") != "new_storm" for a in alerts)), "dust nearby (a station within 50 km reports dust)"),
             (str(sum(a.get("tier") == "new_storm" for a in alerts)), "dust possible (no station reports dust yet)"),
             (f"{rp[li].max():.0%}", f"highest chance on the road, valid {C.clock(pack.t0(k) + np.timedelta64(lead, 'm'))}"),
             (str(int((rp[li] >= what_if).sum())), f"segments at or above the what-if threshold of {what_if:.0%}"),
             (f"{int((now == 1).sum())} of {int((now != 0).sum())}", "reporting stations that report dust now"),
             (C.clock(pack.t0(first)) if first is not None else "none", "first alert of this run (Arizona time)")])
    st.markdown(f'<p class="da-lede">{C.situation(pack, k)}</p>', unsafe_allow_html=True)

    # ---- row 1: main map | image panels | alerts and log
    m, g, r = st.columns([5, 5.2, 3])
    with m:
        C.panel_head(f"Main map: {'chance of dust' if layer == 'Chance' else 'satellite Dust RGB' if layer == 'Satellite' else 'ground gate'}",
                     C.stamp(pack, k, lead if layer == "Chance" else None))
        st.plotly_chart(C.corridor_map(pack, k, layer, li, truth=not is_live, height=470), use_container_width=True, config=C.PLOT_CFG, key="map")
        st.markdown('<p class="da-note">Road: red = dust nearby, amber = dust possible, sand = no alert. Red dots = stations reporting dust now'
                    + ('; green rings = stations that reported dust at the valid time' if not is_live else '') + '. Hover the road for values; scroll to zoom.</p>', unsafe_allow_html=True)
    with g:
        steps = lead // pack.meta.get("step_min", 10)
        later = k + steps if (not is_live and k + steps < n) else None
        top = st.columns(3)
        with top[0]:
            C.panel_head("Satellite at issue", C.clock(pack.t0(k)) + " MST")
            st.image(C.thumb(pack, k, "Satellite"), use_container_width=True)
        with top[1]:
            if later is not None:
                C.panel_head("Satellite at valid time", C.clock(pack.t0(later)) + " MST")
                st.image(C.thumb(pack, later, "Satellite"), use_container_width=True)
            else:
                C.panel_head("Satellite at valid time", "not yet observed")
                st.markdown('<div class="da-body da-note" style="min-height:120px">The satellite view for the valid time appears here once it exists, so the forecast can be checked against it.</div>', unsafe_allow_html=True)
        with top[2]:
            C.panel_head("Ground gate", C.clock(pack.t0(k)) + " MST")
            st.image(C.thumb(pack, k, "Ground"), use_container_width=True)
        bot = st.columns(3)
        for c, (q, ld) in zip(bot, enumerate(pack.leads)):
            with c:
                C.panel_head(f"Chance, {ld} min ahead", "valid " + C.clock(pack.t0(k) + np.timedelta64(ld, "m")))
                st.image(C.thumb(pack, k, "Chance", q, truth=not is_live), use_container_width=True)
        st.markdown('<p class="da-note">Satellite: pink = dust, orange or brown = thick cloud. Ground gate: blue = the surface can release dust. '
                    'Chance: amber to red to white = low to high. All panels show the alerts in force on the road.</p>', unsafe_allow_html=True)
    with r:
        C.panel_head("Alerts in force", f"{len(alerts)} at {C.clock(pack.t0(k))} MST")
        with st.container(height=255, border=False):
            C.alert_rows(alerts)
        C.panel_head("Alert log", "newest first, Arizona time")
        st.markdown(C.log_html(C.event_log(pack, k)), unsafe_allow_html=True)

    # ---- row 2: film strips
    back = [t for t in range(k - 5, k + 1) if t >= 0]
    C.panel_head("Satellite, the last hour", "one frame every 10 minutes, oldest on the left")
    for c, t in zip(st.columns(6), back):
        c.image(C.thumb(pack, t, "Satellite", width=360), caption=C.clock(pack.t0(t)) + " MST", use_container_width=True)
    C.panel_head(f"Forecast for {lead} minutes ahead, the last six issues", "issue time under each frame")
    for c, t in zip(st.columns(6), back):
        c.image(C.thumb(pack, t, "Chance", li, truth=not is_live, width=360),
                caption=f"issued {C.clock(pack.t0(t))}, valid {C.clock(pack.t0(t) + np.timedelta64(lead, 'm'))}", use_container_width=True)

    # ---- row 3: timeline | segment | verification
    a, b, c = st.columns([5, 4.4, 3.2])
    with a:
        C.panel_head(f"Corridor timeline, {lead} minutes ahead", f"{C.clock(pack.t0(0))} to {C.clock(pack.t0(n - 1))} MST, west at the top")
        st.plotly_chart(C.timeline(pack, k, li, height=440), use_container_width=True, config=C.PLOT_CFG, key="tl")
    with b:
        seg = max(range(len(pack.segments)), key=lambda q: rp[:, q].max()) if isinstance(seg_pick, str) else seg_pick
        C.panel_head("Segment: " + C.short(pack.segments[seg]), "chance at each lead through the run")
        st.plotly_chart(C.segment_chart(pack, seg, k, height=300, what_if=what_if), use_container_width=True, config=C.PLOT_CFG, key="seg")
        C.panel_head("Stations reporting dust", "count at each forecast time")
        st.plotly_chart(C.stations_chart(pack, k, height=132), use_container_width=True, config={"displayModeBar": False}, key="stn")
    with c:
        T = pack.meta.get("tiers", {})
        if not is_live:
            tot = C.scorecard(pack)
            C.panel_head("How the alerts verified", "whole run")
            st.plotly_chart(C.scorecard_chart(pack, tot, height=200), use_container_width=True, config={"displayModeBar": False}, key="score")
            st.markdown(f'<p class="da-note">Counted per segment and per forecast. {sum(v[0] - v[1] for v in tot.values())} alerts had no station within 50 km to check. '
                        f'One storm is a small sample. {pack.meta["note"]}</p>', unsafe_allow_html=True)
        C.panel_head("Alert rules", "measured on all 2025 storms")
        rules = ""
        for key, name, rule in (("nearby", "Dust nearby", "a station within 50 km reports dust"), ("new_storm", "Dust possible", "no station within 50 km reports dust")):
            if key in T:
                t = T[key]
                rules += (f'<div class="da-alert" style="border-left-color:{C.RED if key == "nearby" else C.AMBER}"><strong>{name}</strong>'
                          f'<span>When {rule} and the chance is {t["thresholds"][0]:.0%} or more. {t["hit_rate"]:.0%} of these alerts were followed by dust '
                          f'within an hour; they reached {t["coverage"]:.0%} of such cases.</span></div>')
        st.markdown(f'<div class="da-body">{rules}<p class="da-note">Alerts stay on at least {pack.meta.get("min_hold_steps", 3) * pack.meta.get("step_min", 10)} minutes. '
                    f'Model: {", ".join(pack.meta["models"])}.</p></div>', unsafe_allow_html=True)


board()
st.markdown(f'<div class="da-foot">{C.DISCLAIMER} Inputs: GOES (Geostationary Operational Environmental Satellite) imagery, HRRR (High-Resolution Rapid Refresh) '
            f'weather-model fields and airport weather station reports. Forecasts are made every 10 minutes for 15, 30 and 60 minutes ahead. '
            f'MST = Mountain Standard Time (Arizona, all year); UTC = Coordinated Universal Time.</div>', unsafe_allow_html=True)
