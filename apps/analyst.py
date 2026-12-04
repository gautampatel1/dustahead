"""DustAhead for analysts: what the model saw, what it forecast, what it told drivers, and what happened.

    streamlit run apps/analyst.py

Reads the same forecast packs as the driver app (dustahead/app/pack.py). For any forecast time of the live feed or of
a past storm it shows the satellite view, the probability map at the chosen lead and the ground gate; the alerts shown
on Interstate 10 with their tier; a road-by-time picture of the whole run; and, for past storms, a scorecard of the
alerts against what stations reported within the hour, next to the reliability measured on all of 2025.
"""
import numpy as np
import streamlit as st

import common as C

st.set_page_config(page_title="DustAhead · analyst", page_icon="🛰️", layout="wide")
C.css()

live, live_msg = C.load_live()
replays = C.replay_packs()
if live is None and not replays:
    st.title("DustAhead analyst")
    st.error("No forecast packs found. Build them with scripts/35_build_replay_packs.py. " + live_msg)
    st.stop()
options = (["Live"] if live is not None else []) + [str(p) for p in replays]
labels = {"Live": "Live feed"} | {str(p): C.load_pack(p).meta["title"] for p in replays}
src = st.sidebar.selectbox("Source", options, format_func=labels.get)
pack = live if src == "Live" else C.load_pack(replays[[str(p) for p in replays].index(src)])
is_live = src == "Live"
n = len(pack)
k = st.sidebar.slider("Forecast time (10-minute steps)", 0, n - 1, n - 1 if is_live else min(18, n - 1)) if n > 1 else 0
lead = st.sidebar.select_slider("Lead time (minutes)", options=pack.leads, value=pack.leads[min(1, len(pack.leads) - 1)])
li = pack.leads.index(lead)
truth = (not is_live) and st.sidebar.toggle("Show what stations reported at that lead", value=True)
st.sidebar.caption("Model: " + ", ".join(pack.meta["models"]))
st.sidebar.caption(live_msg if is_live else pack.meta["note"])

stale = is_live and C.live_age_min(pack) > C.STALE_MIN
st.markdown('<span class="da-chip %s">%s</span>' % ("stale" if stale else "live" if is_live else "", "Live feed, stale" if stale else "Live feed" if is_live else "Replay"), unsafe_allow_html=True)
st.title(pack.meta["title"] if not is_live else "Live forecast")
st.caption("Forecast made " + C.fmt_time(pack.t0(k)))

# ---- headline numbers for this forecast ----
states = pack.segment_state(k)
alerts = pack.verify(k) if not is_live else [dict(a, verified=None) for a in pack.alerts(k)]
xy, now, y = pack.stations(k)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Road segments under alert", f"{len(alerts)} of {len(states)}")
m2.metric("Dust nearby / dust possible", f"{sum(a.get('tier') != 'new_storm' for a in alerts)} / {sum(a.get('tier') == 'new_storm' for a in alerts)}")
m3.metric("Stations reporting dust now", f"{int((now == 1).sum())}", help=f"{int((now != 0).sum())} airport stations sent a report in the last 20 minutes")
m4.metric(f"Highest chance on the road, +{lead} min", f"{pack.road_p(k)[li].max():.0%}")

# ---- three maps ----
c1, c2, c3 = st.columns(3)
with c1:
    st.caption("Satellite Dust RGB at forecast time · pink = dust, orange = thick cloud")
    st.pyplot(C.draw_map(pack, k, "rgb"), clear_figure=True, use_container_width=True)
with c2:
    st.caption(f"Chance of dust at +{lead} min · black 0 → yellow 1" + (" · green rings = stations that reported dust then" if truth else ""))
    st.pyplot(C.draw_map(pack, k, "prob", li, truth=bool(truth)), clear_figure=True, use_container_width=True)
with c3:
    st.caption("Ground gate: can the surface release dust? · pale = no, brown = yes")
    st.pyplot(C.draw_map(pack, k, "gate"), clear_figure=True, use_container_width=True)
st.caption("White line = Interstate 10 · red dots = stations reporting dust at forecast time · grey dots = stations reporting no dust")

left, right = st.columns([3, 2])
with left:
    st.subheader("Alerts shown to drivers at this forecast")
    if alerts:
        rows = [{"Segment": a["segment"].replace("I-10 ", ""), "Tier": "Dust nearby" if a.get("tier") != "new_storm" else "Dust possible",
                 "Lead": a["lead_min"], "Chance": f"{a['p_max']:.0%}", "Held": "yes" if a.get("held") else "",
                 "Hit rate (2025)": f"{a['hit_rate']:.0%}" if a.get("hit_rate") else "n/a",
                 **({} if is_live else {"Dust followed?": {True: "yes", False: "no", None: "no station"}[a["verified"]]})} for a in alerts]
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Lead = minutes ahead. Hit rate = share of such alerts followed by dust within an hour, measured on all 2025 storms. Held = kept on by the 30-minute minimum hold after the chance fell below the threshold. "
                   "Dust followed = a station within 50 km of the segment reported dust at +15, +30 or +60 min.")
    else:
        st.info("No segment is under alert at this forecast.")
with right:
    st.subheader("Alert policy in this pack")
    T = pack.meta.get("tiers", {})
    for key, name in (("nearby", "Dust nearby (a station within 50 km reports dust)"), ("new_storm", "Dust possible (no station reports dust)")):
        if key in T:
            t = T[key]
            st.markdown(f"**{name}**  \nalert when the chance is {t['thresholds'][0]:.0%} or more · measured on 2025: "
                        f"{t['hit_rate']:.0%} of alerts followed by dust within an hour, {t['coverage']:.0%} of such dust cases reached")

# ---- the whole run: road x time ----
st.subheader(f"The whole run: chance of dust along Interstate 10 at +{lead} min")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rp = pack.a["road_p"][:, li, :].astype(np.float32).T / 255.0            # (segments, time)
fig, ax = plt.subplots(figsize=(13, 3.6), facecolor=C.BG)
ax.set_facecolor(C.BG)
ax.imshow(rp, aspect="auto", origin="upper", vmin=0, vmax=1, cmap="magma", extent=[-0.5, n - 0.5, len(pack.segments) - 0.5, -0.5])
for t in range(n):
    for a in pack.alerts(t):
        s = pack.segments.index(a["segment"])
        ax.plot(t, s, marker="s", ms=3.2, color=C.AMBER if a.get("tier") == "new_storm" else "#7CFFB2", alpha=0.9, lw=0)
ax.axvline(k, color="white", lw=1, alpha=0.8)
towns = pack.meta["towns"]
pick = [0, 4, 7, 11, 15, 18, 22]
ax.set_yticks([p - 0.5 for p in pick]); ax.set_yticklabels([towns[p] for p in pick], color=C.MUTED, fontsize=8)
tk = list(range(0, n, max(1, n // 8)))
ax.set_xticks(tk); ax.set_xticklabels([str(pack.t0(t))[11:16] for t in tk], color=C.MUTED, fontsize=8)
ax.set_xlabel("forecast time (UTC)", color=C.MUTED, fontsize=8)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=0)
fig.subplots_adjust(left=0.09, right=0.995, top=0.98, bottom=0.14)
st.pyplot(fig, clear_figure=True, use_container_width=True)
st.caption("West (top) to east (bottom). Squares = alerts shown: green = dust nearby, amber = dust possible. White line = the forecast selected.")

# ---- scorecard for a past storm ----
if not is_live:
    st.subheader("Scorecard for this storm")
    tot = {"nearby": [0, 0, 0], "new_storm": [0, 0, 0]}                 # shown, checkable, verified
    for t in range(n):
        for a in pack.verify(t):
            r = tot["new_storm" if a.get("tier") == "new_storm" else "nearby"]
            r[0] += 1
            if a["verified"] is not None:
                r[1] += 1; r[2] += int(a["verified"])
    cols = st.columns(2)
    for c, (key, name) in zip(cols, (("nearby", "Dust nearby"), ("new_storm", "Dust possible"))):
        shown, chk, ok = tot[key]
        ref = pack.meta.get("tiers", {}).get(key, {}).get("hit_rate")
        c.metric(f"{name}: alerts followed by dust within the hour", f"{ok} of {chk}" if chk else "none to check",
                 help="Segment-alerts over the whole storm; an alert that stays on for an hour counts six times.")
        c.caption(f"{shown} segment-alerts shown, {shown - chk} with no station within 50 km to check"
                  + (f" · measured on all of 2025: {ref:.0%}" if ref else ""))
    st.caption("One storm is a small sample and its alerts are not independent, so this scorecard illustrates the storm; "
               "the reliability figures quoted to drivers are the ones measured on all 2025 storms. " + pack.meta["note"])

st.markdown(f'<div class="da-foot">{C.DISCLAIMER}</div>', unsafe_allow_html=True)
