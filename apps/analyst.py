"""DustAhead operations board: the forecast for Interstate 10, what drivers are being told, and how it has verified.

    streamlit run apps/analyst.py

Reads forecast packs (dustahead/app/pack.py): the live feed when one is connected, or a replay of a past storm.
Top to bottom: the situation in one sentence and five figures; an interactive map (chance of dust, satellite or ground
layer, the road coloured by alert state, stations); the alerts in force; the corridor timeline (road by time); one road
segment in detail; and for past storms the alerts scored against what stations reported. On the live feed the page
reloads the feed every minute; a replay can be played forward like a recording.
"""
import streamlit as st

import common as C

st.set_page_config(page_title="DustAhead operations board", page_icon="🛣️", layout="wide", initial_sidebar_state="collapsed")
C.css()

live, live_msg = C.load_live()
replays = C.replay_packs()
if live is None and not replays:
    st.title("DustAhead operations board")
    st.error("No forecast data found. Build replay packs with scripts/35_build_replay_packs.py. " + live_msg)
    st.stop()
options = (["Live"] if live is not None else []) + [str(p) for p in replays]
labels = {"Live": "Live feed"} | {str(p): C.load_pack(p).meta["title"] for p in replays}

ctl = st.columns([2.2, 3.0, 0.9, 1.5, 2.3])
src = ctl[0].selectbox("Showing", options, format_func=labels.get)
is_live = src == "Live"
base = live if is_live else C.load_pack(replays[[str(p) for p in replays].index(src)])
if st.session_state.get("src_seen") != src:                       # new source: start where the storm is under way
    st.session_state.update(src_seen=src, k=len(base) - 1 if is_live else min(18, len(base) - 1), playing=False)
lead = ctl[3].radio("Minutes ahead", base.leads, index=min(1, len(base.leads) - 1), horizontal=True)
layer = ctl[4].radio("Map layer", ["Chance", "Satellite", "Ground"], horizontal=True,
                     help="Chance = chance of dust at the chosen minutes ahead. Satellite = Dust RGB (red-green-blue) composite: pink is dust, "
                          "orange is thick cloud. Ground = where the surface can release dust (brown).")
if not is_live:
    ctl[1].slider("Forecast time (10-minute steps)", 0, len(base) - 1, key="k")
    if ctl[2].button("Pause" if st.session_state["playing"] else "Play", use_container_width=True, help="Step through the storm, one forecast every two seconds."):
        st.session_state["playing"] = not st.session_state["playing"]
        st.rerun()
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
            st.session_state["k"] = (st.session_state["k"] + 1) % len(pack)
        k = min(st.session_state["k"], len(pack) - 1)
    stale = is_live and C.live_age_min(pack) > C.STALE_MIN
    C.header("DustAhead operations board", pack, k, is_live, stale)
    if stale:
        st.error(live_msg)
    alerts = pack.verify(k) if not is_live else [dict(a, verified=None) for a in pack.alerts(k)]
    xy, now, _ = pack.stations(k)
    rp = pack.road_p(k)
    st.markdown(f'<p class="da-lede">{C.situation(pack, k)}</p>', unsafe_allow_html=True)
    C.facts([(f"{len(alerts)} of {len(pack.segments)}", "road segments under alert"),
             (str(sum(a.get("tier") != "new_storm" for a in alerts)), "alerts with dust already reported nearby"),
             (str(sum(a.get("tier") == "new_storm" for a in alerts)), "alerts for a possible new storm"),
             (f"{rp[li].max():.0%}", f"highest chance on the road, {lead} minutes ahead"),
             (f"{int((now == 1).sum())} of {int((now != 0).sum())}", "reporting stations that report dust now")])

    left, right = st.columns([2.05, 1])
    with left:
        st.plotly_chart(C.corridor_map(pack, k, layer, li, truth=not is_live), use_container_width=True, config=C.PLOT_CFG, key="map")
        st.markdown('<p class="da-note">Interstate 10 is drawn in red where dust is reported nearby, yellow where a new storm is possible, and dark '
                    'grey where there is no alert. Large red dots are airport weather stations reporting dust now; small grey dots report none. '
                    + ('Green halos mark stations that reported dust at the chosen minutes ahead. ' if not is_live else '')
                    + 'Hover the road for the chance on each segment. Scroll to zoom.</p>', unsafe_allow_html=True)
        st.markdown("## Stations reporting dust, through the run")
        st.plotly_chart(C.stations_chart(pack, k), use_container_width=True, config={"displayModeBar": False}, key="stn")
    with right:
        st.markdown("## Alerts in force")
        C.alert_rows(alerts, 9)
        if len(alerts) > 9:
            st.markdown(f'<p class="da-note">and {len(alerts) - 9} more, further east.</p>', unsafe_allow_html=True)

    st.markdown(f"## Corridor timeline, {lead} minutes ahead")
    st.markdown('<p class="da-note">Each row is a stretch of Interstate 10, west at the top. Each column is one forecast. Colour is the chance of dust; '
                'squares mark the alerts drivers were shown. The blue line is the forecast in view.</p>', unsafe_allow_html=True)
    st.plotly_chart(C.timeline(pack, k, li), use_container_width=True, config=C.PLOT_CFG, key="tl")

    a, b = st.columns([1.55, 1])
    with a:
        st.markdown("## One segment in detail")
        worst = max(range(len(pack.segments)), key=lambda n: rp[:, n].max())
        seg = st.selectbox("Road segment", range(len(pack.segments)), index=worst, format_func=lambda n: C.short(pack.segments[n]), label_visibility="collapsed")
        st.plotly_chart(C.segment_chart(pack, seg, k), use_container_width=True, config=C.PLOT_CFG, key="seg")
        st.markdown('<p class="da-note">Yellow bands are the times an alert was shown for this segment. Red ticks along the bottom are the times a '
                    'station within 50 km reported dust. A good forecast puts the band before the ticks.</p>', unsafe_allow_html=True)
    with b:
        T = pack.meta.get("tiers", {})
        if not is_live:
            st.markdown("## How the alerts verified")
            tot = C.scorecard(pack)
            st.plotly_chart(C.scorecard_chart(pack, tot), use_container_width=True, config={"displayModeBar": False}, key="score")
            st.markdown(f'<p class="da-note">Counted per segment and per forecast, so an alert that stays on for an hour counts six times. '
                        f'{sum(v[0] - v[1] for v in tot.values())} alerts had no station within 50 km to check. One storm is a small sample; '
                        f'the figures quoted to drivers are the ones for all 2025 storms. {pack.meta["note"]}</p>', unsafe_allow_html=True)
        st.markdown("## Alert rules")
        for key, name, rule in (("nearby", "Dust nearby", "a station within 50 km reports dust"), ("new_storm", "Dust possible", "no station within 50 km reports dust")):
            if key in T:
                t = T[key]
                st.markdown(f'<div class="da-alert" style="border-left-color:{C.RED if key == "nearby" else C.AMBER}"><strong>{name}</strong>'
                            f'<span>When {rule} and the chance on the road is {t["thresholds"][0]:.0%} or more. On all 2025 storms, {t["hit_rate"]:.0%} of these alerts '
                            f'were followed by dust within an hour, and they reached {t["coverage"]:.0%} of such dust cases.</span></div>', unsafe_allow_html=True)
        st.markdown(f'<p class="da-note">An alert stays on for at least {pack.meta.get("min_hold_steps", 3) * pack.meta.get("step_min", 10)} minutes. '
                    f'Model: {", ".join(pack.meta["models"])}.</p>', unsafe_allow_html=True)


board()
st.markdown(f'<div class="da-foot">{C.DISCLAIMER} Forecasts use GOES (Geostationary Operational Environmental Satellite) imagery, HRRR (High-Resolution '
            f'Rapid Refresh) weather-model fields and airport weather station reports, and are made every 10 minutes for 15, 30 and 60 minutes ahead.</div>',
            unsafe_allow_html=True)
