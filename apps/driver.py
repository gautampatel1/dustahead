"""DustAhead for drivers: is dust expected on my stretch of Interstate 10 in the next hour?

    streamlit run apps/driver.py

The driver picks a stretch of road (kept in the page address, so the page can be bookmarked) and reads the answer on
a panel styled after a highway message sign: dust nearby, dust possible, or nothing expected, with what to do and how
reliable that kind of alert has been. Below it: the whole road as a strip, a map, and how to get phone notifications
(ntfy topics, one per road segment, sent by scripts/36_live_worker.py --push). The page reloads the live feed every
minute and shows a banner with a tone when the chosen stretch gets worse. Without a fresh live feed it replays a past
storm and says so.
"""
import streamlit as st

import common as C

st.set_page_config(page_title="DustAhead: dust on Interstate 10", page_icon="🛣️", layout="centered", initial_sidebar_state="collapsed")
C.css()

live, live_msg = C.load_live()
replays = C.replay_packs()
live_ok = live is not None and C.live_age_min(live) <= C.STALE_MIN
if live is None and not replays:
    st.title("DustAhead")
    st.error("No forecast is available yet. " + live_msg)
    st.stop()
options = (["Live"] if live_ok else []) + [str(p) for p in replays]
labels = {"Live": "Live now"} | {str(p): "Replay: " + C.load_pack(p).meta["title"] for p in replays}
qp = st.query_params
st.session_state.setdefault("src", qp["src"] if qp.get("src") in options else options[0])
src = st.session_state["src"] if st.session_state["src"] in options else options[0]
is_live = src == "Live"
pack = live if is_live else C.load_pack(replays[[str(p) for p in replays].index(src)])
towns = pack.meta["towns"]
st.session_state.setdefault("frm", qp["from"] if qp.get("from") in towns else "Phoenix")
st.session_state.setdefault("to", qp["to"] if qp.get("to") in towns else "Tucson")
if not is_live and st.session_state.get("src_seen") != src:
    st.session_state.update(src_seen=src, playing=False, k=min(int(qp["k"]) if str(qp.get("k", "")).isdigit() else 18, len(pack) - 1))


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
    worst = None
    for n in mine:
        a = states[n]["alert"]
        if a and (worst is None or (C.LEVEL[C.level_of(a)]["rank"], -a["lead_min"]) > (C.LEVEL[C.level_of(worst)]["rank"], -worst["lead_min"])):
            worst = a
    level = C.level_of(worst)
    where = C.short(worst["segment"]) if worst else f"{towns[i]} to {towns[j]}"
    C.header("DustAhead", p, k, is_live, False)
    st.markdown(f'<div class="da-sign {level}" role="status"><div class="where">Interstate 10, {where}</div>'
                f'<div class="msg">{C.headline(worst)}</div></div>', unsafe_allow_html=True)
    st.markdown(f'<p class="da-do">{C.advice(level)}</p>' + (f'<p class="da-note">{C.odds(worst)}</p>' if worst and C.odds(worst) else ''), unsafe_allow_html=True)
    key = f"last:{src}:{i}:{j}"                      # in-page message: banner and tone when the stretch gets worse
    if C.LEVEL[level]["rank"] > C.LEVEL[st.session_state.get(key, "clear")]["rank"]:
        st.toast(f"{C.headline(worst)}: {where}", icon="⚠️")
        st.html("""<script>try{const c=new (window.AudioContext||window.webkitAudioContext)();const o=c.createOscillator();
            const g=c.createGain();o.frequency.value=880;o.connect(g);g.connect(c.destination);g.gain.value=0.08;o.start();
            setTimeout(()=>{o.stop();c.close()},450)}catch(e){}</script>""", unsafe_allow_javascript=True)
    st.session_state[key] = level

    c1, c2 = st.columns(2)
    c1.selectbox("My stretch, from", towns, key="frm")
    c2.selectbox("to", towns, key="to")
    st.markdown("## The whole road, west to east")
    st.plotly_chart(C.strip(p, k, mine), use_container_width=True, config={"displayModeBar": False}, key="strip")
    st.markdown('<p class="da-note">Red: dust reported nearby. Yellow: a new storm is possible. Grey: no alert. The blue box is your stretch.</p>', unsafe_allow_html=True)
    others = [s["alert"] for n, s in enumerate(states) if s["alert"] and n not in mine]
    if others:
        st.markdown("## Alerts elsewhere on Interstate 10")
        C.alert_rows(others, 6)
    st.markdown("## Your stretch on the map, 30 minutes ahead")
    st.plotly_chart(C.corridor_map(p, k, "Chance", min(1, len(p.leads) - 1), mine, height=300, focus=True), use_container_width=True, config={"displayModeBar": False}, key="dmap")
    st.markdown('<p class="da-note">Shading is the chance of dust in 30 minutes. Red dots are airport weather stations reporting dust now.</p>', unsafe_allow_html=True)

    if not is_live:
        st.markdown("## Replay controls")
        st.slider("Time in the storm (10-minute steps)", 0, len(p) - 1, key="k")
        b1, b2 = st.columns([1, 3])
        if b1.button("Pause" if st.session_state.get("playing") else "Play", use_container_width=True):
            st.session_state["playing"] = not st.session_state.get("playing")
            st.rerun()
        b2.markdown(f'<p class="da-note">{p.meta["note"]}</p>', unsafe_allow_html=True)
    st.query_params.update({"from": st.session_state["frm"], "to": st.session_state["to"], "src": src} | ({} if is_live else {"k": str(k)}))
    with st.expander("Get alerts on your phone"):
        st.markdown("Alerts for your stretch can reach your phone when this page is closed, through ntfy, a free notification app that needs no account.\n\n"
                    "1. Install the ntfy app, or open a link below in your browser and allow notifications.\n"
                    "2. Subscribe to the topic of each segment you drive:")
        for n in mine:
            topic = f"{C.PUSH_PREFIX}-{n + 1:02d}"
            st.markdown(f"   - [{topic}](https://ntfy.sh/{topic}) for {C.short(p.segments[n])}")
        st.markdown('<p class="da-note">One notification is sent when an alert switches on for a segment, while the live forecast is running. Topic names are '
                    'public: anyone who knows one can read it. Set this up before you drive, or let a passenger check.</p>', unsafe_allow_html=True)


board()
if len(options) > 1 or not is_live:
    with st.expander("Showing: " + labels[src]):
        pick = st.selectbox("Forecast to show", options, index=options.index(src), format_func=labels.get, label_visibility="collapsed")
        if pick != src:
            st.session_state["src"] = pick
            st.rerun()
        if not live_ok:
            st.markdown(f'<p class="da-note">{live_msg}</p>', unsafe_allow_html=True)
st.markdown(f'<div class="da-foot">{C.DISCLAIMER} The reliability figures were measured on the 2025 dust storms in Arizona and New Mexico, on storms the '
            f'model had not trained on, against airport weather stations.</div>', unsafe_allow_html=True)
