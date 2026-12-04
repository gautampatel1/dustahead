"""DustAhead for drivers: is dust expected on my stretch of Interstate 10 in the next hour?

    streamlit run apps/driver.py

One question, one answer. The driver picks a stretch of road (kept in the page address, so the page can be bookmarked)
and sees one of three states, each with the measured reliability of that kind of alert:
  dust nearby   - a station within 50 km already reports dust and the model expects it on the road
  dust possible - no station reports dust yet; most of these do not verify, and the page says so
  clear         - nothing expected in the next hour
The page refreshes itself; when the state of the chosen stretch gets worse it shows a banner and plays a tone.
Phone notifications go through ntfy topics, one per road segment (sent by scripts/36_live_worker.py --push).
Source: the live feed when it is fresh, otherwise a replay of a past storm, always labelled as a replay.
"""
import streamlit as st

import common as C

st.set_page_config(page_title="DustAhead · I-10 dust alerts", page_icon="🌫️", layout="centered")
C.css()
RANK = {"clear": 0, "possible": 1, "nearby": 2}
PUSH_PREFIX = "dustahead-i10"

live, live_msg = C.load_live()
replays = C.replay_packs()
live_ok = live is not None and C.live_age_min(live) <= C.STALE_MIN
if live is None and not replays:
    st.title("DustAhead")
    st.error("No forecast data is available yet. " + live_msg)
    st.stop()

# ---- source: live when fresh, else a past storm ----
options = (["Live"] if live_ok else []) + [str(p) for p in replays]
labels = {"Live": "Live now"} | {str(p): "Replay · " + C.load_pack(p).meta["title"] for p in replays}
qp = st.query_params
src = st.sidebar.selectbox("Showing", options, format_func=labels.get,
                           index=options.index(qp["src"]) if qp.get("src") in options else 0)
pack = live if src == "Live" else C.load_pack(replays[[str(p) for p in replays].index(src)])
is_live = src == "Live"
towns = pack.meta["towns"]

# ---- the driver's stretch (kept in the page address so the page can be bookmarked) ----
st.session_state.setdefault("frm", qp["from"] if qp.get("from") in towns else "Phoenix")
st.session_state.setdefault("to", qp["to"] if qp.get("to") in towns else "Tucson")
if not is_live:
    st.session_state.setdefault("k", min(int(qp["k"]) if str(qp.get("k", "")).isdigit() else 0, len(pack) - 1))


@st.fragment(run_every=(60 if is_live else 2 if st.session_state.get("playing") else None))
def board():
    p = pack
    if is_live:
        fresh, _ = C.load_live()
        p = fresh or p
        k = len(p) - 1
    else:
        if st.session_state.get("playing"):
            st.session_state["k"] = (st.session_state["k"] + 1) % len(p)
        k = min(st.session_state["k"], len(p) - 1)
    i, j = sorted((towns.index(st.session_state["frm"]), towns.index(st.session_state["to"])))
    if i == j:
        j = min(i + 1, len(towns) - 1); i = j - 1
    mine = list(range(i, j))
    states = p.segment_state(k)
    worst, level, title, colour = None, "clear", *C.headline(None)[1:]
    for n_ in mine:
        a = states[n_]["alert"]
        lv = C.headline(a)[0]
        if RANK[lv] > RANK[level] or (a and worst and RANK[lv] == RANK[level] and a["lead_min"] < worst["lead_min"]):
            worst, (level, title, colour) = a, C.headline(a)
    where = worst["segment"].replace("I-10 ", "") if worst else f"{towns[i]} \u2192 {towns[j]}"
    st.markdown('<span class="da-chip %s">%s</span> <span class="da-brand">DustAhead · Interstate 10</span>'
                % ("live" if is_live else "", "Live" if is_live else "Replay of a past storm"), unsafe_allow_html=True)
    st.markdown(f"""<div class="da-card" style="background:{colour}22; border-color:{colour}">
        <div class="sub">{where}</div><h2 style="color:{colour}">{title}</h2>
        <p>{C.advice(level)}</p>{f'<p class="sub">{C.odds(worst)}</p>' if worst and C.odds(worst) else ''}</div>""", unsafe_allow_html=True)
    # in-app message: banner + tone when the chosen stretch gets worse than it was at the last look
    key = f"last:{src}:{i}:{j}"
    before = st.session_state.get(key, "clear")
    if RANK[level] > RANK[before]:
        st.toast(f"{title} · {where}", icon="⚠️")
        st.html("""<script>try{const c=new (window.AudioContext||window.webkitAudioContext)();const o=c.createOscillator();
            const g=c.createGain();o.frequency.value=880;o.connect(g);g.connect(c.destination);g.gain.value=0.08;o.start();
            setTimeout(()=>{o.stop();c.close()},450)}catch(e){}</script>""", unsafe_allow_javascript=True)
    st.session_state[key] = level
    st.caption("Forecast made " + C.fmt_time(p.t0(k)) + (" · " + live_msg if is_live else ""))

    st.markdown(C.strip_html(states, mine), unsafe_allow_html=True)
    st.markdown(f'<div class="da-ends" style="margin:6px 0 14px 0"><span style="color:{C.RED}">■ dust nearby</span>'
                f'<span style="color:{C.AMBER}">■ dust possible</span><span>■ nothing expected</span><span style="color:#7FD4FF">▢ your stretch</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.selectbox("My stretch: from", towns, key="frm")
    c2.selectbox("to", towns, key="to")
    if not is_live:
        st.slider("Replay: time in the storm (10-minute steps)", 0, len(p) - 1, key="k")
        b1, b2 = st.columns([1, 3])
        if b1.button("Pause" if st.session_state.get("playing") else "Play", use_container_width=True):
            st.session_state["playing"] = not st.session_state.get("playing")
            st.rerun()
        b2.caption(p.meta["note"])
    st.query_params.update({"from": st.session_state["frm"], "to": st.session_state["to"], "src": src} | ({} if is_live else {"k": str(k)}))
    others = [s for n_, s in enumerate(states) if s["alert"] and n_ not in mine]
    if others:
        with st.expander(f"Alerts elsewhere on Interstate 10 ({len(others)})"):
            for s in others:
                st.markdown(f"- **{s['segment'].replace('I-10 ', '')}** · {C.headline(s['alert'])[1].lower()}")
    with st.expander("Map: where the model expects dust in 30 minutes"):
        st.pyplot(C.draw_map(p, k, "prob", min(1, len(p.leads) - 1), mine), clear_figure=True, use_container_width=True)
        st.caption("Bright = dust likely. White line = Interstate 10, blue = your stretch, red dots = airport weather stations reporting dust now.")
    with st.expander("Get alerts on your phone"):
        st.markdown("""Alerts for your stretch can reach your phone even when this page is closed, through **ntfy**, a free
notification app (no account needed).

1. Install the **ntfy** app (Android or iPhone), or open a link below in a browser and allow notifications.
2. Subscribe to the topic of each segment you drive:""")
        for n_ in mine:
            topic = f"{PUSH_PREFIX}-{n_ + 1:02d}"
            st.markdown(f"   - `{topic}` · {p.segments[n_].replace('I-10 ', '')} · [open](https://ntfy.sh/{topic})")
        st.caption("A notification is sent once when an alert switches on for a segment, while the live forecast is running. "
                   "Topics are public by name: anyone who knows a topic name can read it.")
        st.caption("While this page is open it also refreshes itself every minute and shows a banner with a tone when your stretch gets worse. "
                   "Do not use your phone while driving: set this up before you leave, or let a passenger check.")


board()

st.markdown(f'<div class="da-foot">{C.DISCLAIMER}<br>Reliability figures were measured on the 2025 dust storms in Arizona and New Mexico, '
            f'on storms the model had not trained on, against airport weather stations.</div>', unsafe_allow_html=True)
