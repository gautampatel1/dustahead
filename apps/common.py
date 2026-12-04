"""Shared by the two apps: where the forecast packs are, how they are loaded, the look, and every figure.

The apps read forecast packs only (dustahead/app/pack.py): replay packs of past storms from the folder `app_data`
(or the folder in the environment variable DUSTAHEAD_PACKS) and, when there is one, the live feed `live.npz` - a local
file, or a web address in the environment variable DUSTAHEAD_LIVE_URL when the apps run on a public host and the model
runs elsewhere. Nothing here imports torch.

Look: the project theme, as in the decks (dark earth, sand text, amber and sky-blue accents; Space Grotesk headings,
Inter text). A dense monitoring board: every panel carries its own timestamp. Charts are interactive (Plotly): hover
for values, scroll to zoom, double-click to reset. Image panels are drawn with Pillow from the pack's own grid.
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dustahead.app.pack import Pack, list_packs  # noqa: E402

PACKS = Path(os.environ.get("DUSTAHEAD_PACKS", ROOT / "app_data"))
LIVE_URL = os.environ.get("DUSTAHEAD_LIVE_URL", "")
STALE_MIN = 40          # a live feed older than this is shown as stale, never as current
PUSH_PREFIX = "dustahead-i10"

# The project theme (the same palette as the decks): dark earth, sand text, amber and sky-blue accents.
BG, PANEL, RULE, INK, MUTED = "#1D1611", "#2A1F17", "#4D3A28", "#F4EAD9", "#B9A88F"
RED, AMBER, GREEN, BLUE, IDLE = "#FF5A4D", "#E8A34A", "#6FD39A", "#7CC0E8", "#6B5B4A"
GRID = "#3A2C20"
LEAD_COLOURS = ["#F4EAD9", "#7CC0E8", "#4E86A8"]         # +15, +30, +60 min: nearer lead = brighter line
DISCLAIMER = ("DustAhead is a research prototype from a Northeastern University course project. It is not an official "
              "warning and does not replace the National Weather Service. When a Dust Storm Warning is in effect, follow it.")
# chance of dust -> colour, for the map panels and the corridor timeline (nothing drawn below 10 %)
RAMP = [(0.00, (232, 163, 74, 0)), (0.10, (232, 163, 74, 0)), (0.30, (232, 163, 74, 170)), (0.50, (245, 120, 40, 215)),
        (0.80, (255, 70, 60, 240)), (1.00, (255, 235, 225, 255))]
SCALE = [[0.0, "#2A1F17"], [0.10, "#2A1F17"], [0.30, "#B5782F"], [0.50, "#F07828"], [0.80, "#FF463C"], [1.0, "#FFEBE1"]]


# ---------------------------------------------------------------- data
@st.cache_resource(show_spinner=False)
def _load(path: str, stamp: float) -> Pack:
    return Pack(path)


def load_pack(path: Path) -> Pack:
    return _load(str(path), path.stat().st_mtime)


@st.cache_data(ttl=120, show_spinner=False)
def _fetch(url: str) -> bytes:
    return urllib.request.urlopen(url, timeout=20).read()


def load_live() -> tuple[Pack | None, str]:
    """(pack or None, plain-language status). Never raises: a missing or broken feed is reported, not hidden."""
    try:
        if LIVE_URL:
            pack = Pack(io.BytesIO(_fetch(LIVE_URL)))
        elif (PACKS / "live.npz").exists():
            pack = load_pack(PACKS / "live.npz")
        else:
            return None, "No live feed is connected, so past storms are shown."
    except Exception as e:  # noqa: BLE001
        return None, f"The live feed could not be read ({type(e).__name__}), so past storms are shown."
    age = live_age_min(pack)
    if age > STALE_MIN:
        return pack, f"The live feed stopped {fmt_age(age)} ago. What it shows is not current."
    return pack, f"Live feed, updated {fmt_age(age)} ago."


def live_age_min(pack: Pack) -> float:
    last = pack.t0(len(pack) - 1).astype("datetime64[s]").astype(dt.datetime)
    return (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - last).total_seconds() / 60


def fmt_age(minutes: float) -> str:
    return f"{minutes:.0f} min" if minutes < 120 else f"{minutes / 60:.0f} h" if minutes < 2880 else f"{minutes / 1440:.0f} days"


def as_dt(t) -> dt.datetime:
    return np.datetime64(t, "s").astype(dt.datetime)


def local(t) -> dt.datetime:
    """Arizona local time: Mountain Standard Time all year, UTC-7 (New Mexico is an hour ahead in summer)."""
    return as_dt(t) - dt.timedelta(hours=7)


def fmt_time(t) -> str:
    d = local(t)                # no %-I here: that strftime code does not exist on Windows
    return f"{d.hour % 12 or 12}:{d:%M %p} Arizona time, {d.day} {d:%B %Y} ({as_dt(t):%H:%M} UTC)"


def replay_packs() -> list[Path]:
    return list_packs(PACKS) if PACKS.exists() else []


def short(segment: str) -> str:
    return segment.replace("I-10 ", "").replace(" → ", " to ")


# ---------------------------------------------------------------- wording
def when(a: dict) -> str:
    return "now" if a["lead_min"] <= 15 else f"in about {a['lead_min']} minutes"


def odds(a: dict) -> str:
    """The measured reliability of this kind of alert, in plain words; empty when it was not measured."""
    hr = a.get("hit_rate")
    if not hr:
        return ""
    if a.get("tier") == "new_storm":
        return f"About 1 in {round(1 / hr)} alerts like this is followed by dust within an hour."
    return f"About {round(hr * 5)} in 5 alerts like this are followed by dust within an hour."


def level_of(a: dict | None) -> str:
    return "clear" if a is None else "possible" if a.get("tier") == "new_storm" else "nearby"


LEVEL = {"nearby": dict(name="Dust nearby", colour=RED, rank=2), "possible": dict(name="Dust possible", colour=AMBER, rank=1),
         "clear": dict(name="No alert", colour=IDLE, rank=0)}


def headline(a: dict | None) -> str:
    return "No dust expected in the next hour" if a is None else f"Dust possible {when(a)}" if a.get("tier") == "new_storm" else f"Dust {when(a)}"


def advice(level: str) -> str:
    return {"nearby": "Slow down early. If visibility drops, pull completely off the road, turn off all lights, keep your "
                      "seat belt on and your foot off the brake, and wait for it to pass.",
            "possible": "No station reports dust yet. Stay alert, check the official warning, and be ready to slow down and pull off.",
            "clear": "Conditions change quickly in the desert. Check again before a long stretch."}[level]


def situation(pack: Pack, k: int) -> str:
    """One plain sentence on the whole corridor at forecast k."""
    al = pack.alerts(k)
    if not al:
        return "No alert on Interstate 10 between the California line and El Paso."
    idx = sorted(pack.segments.index(a["segment"]) for a in al)
    towns = pack.meta["towns"]
    near = sum(a.get("tier") != "new_storm" for a in al)
    span = f"between {towns[idx[0]]} and {towns[idx[-1] + 1]}"
    kinds = (f"{near} with dust already reported nearby, {len(al) - near} for a possible new storm" if near and near < len(al)
             else "dust is already reported nearby" if near else "no station reports dust yet, so these are possible new storms")
    return f"{len(al)} of {len(pack.segments)} road segments are under alert {span}: {kinds}."


# ---------------------------------------------------------------- look
def css() -> None:
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');
    html, body, [data-testid="stAppViewContainer"], .stMarkdown, p, li, label, input, button {{font-family:'Inter', Arial, sans-serif;}}
    h1, h2, h3, .da-num, .da-sign .msg, .da-bar b, .da-clock {{font-family:'Space Grotesk', Arial, sans-serif;}}
    [data-testid="stHeader"] {{background:transparent; height:0;}}
    #MainMenu, footer {{visibility:hidden;}}
    .block-container {{padding:0.7rem 1.1rem 2rem 1.1rem; max-width:100%;}}
    [data-testid="stVerticalBlock"] {{gap:0.3rem;}}
    [data-testid="stMarkdownContainer"]:has(.da-h), [data-testid="stMarkdownContainer"]:has(.da-lede), [data-testid="stMarkdownContainer"]:has(.da-note) {{margin-bottom:0 !important;}}
    [data-testid="stElementContainer"]:has(.da-h) {{min-height:31px; margin-bottom:-0.3rem;}}
    [data-testid="stElementContainer"]:has(.da-lede) {{min-height:30px;}}
    [data-testid="stElementContainer"]:has(.da-facts), [data-testid="stElementContainer"]:has(.da-bar) {{margin-bottom:0.3rem;}}
    [data-testid="stHorizontalBlock"] {{gap:0.6rem;}}
    .da-bar {{background:linear-gradient(100deg, #1D1611 0%, #2B1F16 55%, #5A3A1E 100%); border:1px solid {RULE}; border-bottom:3px solid {AMBER};
              padding:10px 16px; display:flex; flex-wrap:wrap; gap:4px 26px; align-items:center;}}
    .da-bar b {{font-size:1.45rem; font-weight:700; color:{INK};}}
    .da-bar .t {{font-size:.86rem; color:{MUTED}; line-height:1.25;}} .da-bar .t i {{font-style:normal; color:{INK}; font-weight:600; font-size:.98rem; display:block;}}
    .da-bar .state {{margin-left:auto; text-align:right;}}
    .dot {{display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:7px; background:{IDLE};}}
    .dot.live {{background:{GREEN}; box-shadow:0 0 0 4px rgba(111,211,154,.2);}} .dot.stale {{background:{RED};}} .dot.replay {{background:{BLUE};}}
    .da-facts {{display:grid; grid-template-columns:repeat(auto-fit, minmax(140px, 1fr)); gap:.6rem;}}
    .da-facts div {{background:{PANEL}; border:1px solid {RULE}; padding:9px 13px 8px 13px;}}
    .da-facts div.hot {{background:#1F3A4D; border-color:{BLUE};}}
    .da-facts .da-num {{font-size:2.0rem; font-weight:700; line-height:1.05; font-variant-numeric:tabular-nums; display:block;}}
    .da-facts small {{display:block; color:{MUTED}; font-size:.8rem; line-height:1.25; margin-top:3px;}}
    .da-h {{display:flex; justify-content:space-between; align-items:baseline; gap:10px; background:#3A2716; border:1px solid {RULE}; border-bottom:0;
            padding:6px 10px; margin:0; font-size:.86rem; font-weight:600; line-height:1.3;}}
    .da-h span {{color:{MUTED}; font-weight:400; font-size:.78rem; text-align:right;}}
    .da-body {{background:{PANEL}; border:1px solid {RULE}; padding:8px 10px;}}
    [data-testid="stPlotlyChart"], [data-testid="stImage"] {{background:{PANEL}; border:1px solid {RULE};}}
    [data-testid="stImage"] img {{display:block; width:100%;}}
    [data-testid="stImageCaption"] {{font-size:.78rem; color:{MUTED}; padding:3px 0 4px 0; margin:0;}}
    .da-alert {{border-left:5px solid {IDLE}; padding:5px 10px 6px 10px; margin:0 0 5px 0; background:#231A13;}}
    .da-alert strong {{display:block; font-size:.92rem;}} .da-alert span {{color:{MUTED}; font-size:.8rem; line-height:1.3;}}
    .da-log {{font-size:.8rem; line-height:1.5; font-variant-numeric:tabular-nums; max-height:250px; overflow-y:auto;}}
    .da-log div {{border-bottom:1px solid {GRID}; padding:2px 0;}} .da-log b {{color:{INK}; font-weight:600; margin-right:8px;}} .da-log div {{color:{MUTED};}}
    .da-note, p.da-note {{color:{MUTED}; font-size:.8rem !important; line-height:1.4; margin:.15rem 0 .35rem 0 !important;}}
    p.da-lede {{font-size:1.02rem !important; line-height:1.4; margin:.1rem 0 .4rem 0 !important;}}
    .da-sign {{background:#0F0B08; border:3px solid {RULE}; border-radius:6px; padding:18px 20px 16px 20px;}}
    .da-sign .where {{color:{MUTED}; font-size:.95rem; margin-bottom:6px;}}
    .da-sign .msg {{font-size:2.05rem; font-weight:700; line-height:1.12; color:{AMBER};}}
    .da-sign.clear .msg {{color:{GREEN};}} .da-sign.nearby .msg {{color:{RED};}}
    .da-do {{font-size:1.05rem; line-height:1.5; margin:0;}}
    h2 {{font-size:1.1rem !important; font-weight:700 !important; margin:0 !important; padding:.7rem 0 .25rem 0 !important; line-height:1.3 !important;}}
    [data-testid="stElementContainer"]:has(h2) {{min-height:2.6rem;}}
    [data-testid="stElementContainer"]:has(.da-sign) {{margin-top:.5rem;}}
    [data-testid="stMarkdownContainer"]:has(.da-do) {{margin-bottom:0 !important;}}
    .da-foot {{color:{MUTED}; font-size:.8rem; line-height:1.45; margin-top:18px; padding-top:8px; border-top:1px solid {RULE};}}
    div[data-testid="stSlider"] label, div[data-testid="stRadio"] label, div[data-testid="stSelectbox"] label {{font-size:.8rem;}}
    @media (max-width: 640px) {{ .da-bar .state {{margin-left:0; text-align:left;}} .da-sign .msg {{font-size:1.7rem;}} }}
    </style>""", unsafe_allow_html=True)


def clock(t) -> str:
    """12-hour Arizona time, e.g. 3:30 PM."""
    d = local(t)
    return f"{d.hour % 12 or 12}:{d:%M %p}"


def stamp(pack: Pack, k: int, lead: int | None = None) -> str:
    """Panel timestamp: when the forecast was issued and, with a lead, the time it is valid for (Arizona time, MST)."""
    t = pack.t0(k)
    if lead is None:
        return f"observed {clock(t)} MST · {as_dt(t):%H:%M} UTC"
    v = t + np.timedelta64(lead, "m")
    return f"issued {clock(t)} · valid {clock(v)} MST"


def panel_head(title: str, right: str = "") -> None:
    st.markdown(f'<div class="da-h">{title}<span>{right}</span></div>', unsafe_allow_html=True)


def header(title: str, pack: Pack, k: int, is_live: bool, stale: bool, msg: str = "") -> None:
    """Top bar: what this is, when the forecast in view was issued (both clocks and the date), what it covers, and the
    state of the feed. MST = Mountain Standard Time, which Arizona keeps all year (UTC-7)."""
    t = pack.t0(k)
    last = pack.t0(len(pack) - 1)
    step = pack.meta.get("step_min", 10)
    dot = "stale" if stale else "live" if is_live else "replay"
    state = "Live feed stopped" if stale else "Live, monitoring" if is_live else "Replay"
    sub = (msg if is_live else f"{pack.meta['title']} · forecast {k + 1} of {len(pack)}")
    nxt = f"next update about {clock(last + np.timedelta64(step + 6, 'm'))} MST" if is_live and not stale else f"run {clock(pack.t0(0))} to {clock(last)} MST"
    st.markdown(f'<div class="da-bar"><b>{title}</b>'
                f'<div class="t">Forecast issued<i>{clock(t)} MST, {local(t).day} {local(t):%b %Y}</i></div>'
                f'<div class="t">Universal time<i>{as_dt(t):%H:%M} UTC, {as_dt(t).day} {as_dt(t):%b}</i></div>'
                f'<div class="t">Valid for<i>{clock(t + np.timedelta64(pack.leads[0], "m"))} to {clock(t + np.timedelta64(pack.leads[-1], "m"))} MST</i></div>'
                f'<div class="t">Updates<i>every {step} min · {nxt}</i></div>'
                f'<div class="t state"><i><span class="dot {dot}"></span>{state}</i>{sub}</div></div>', unsafe_allow_html=True)


def facts(items: list[tuple]) -> None:
    """A row of tiles: (value, label) or (value, label, True) for the highlighted one."""
    st.markdown('<div class="da-facts">' + "".join(f'<div class="{"hot" if len(it) > 2 and it[2] else ""}"><span class="da-num">{it[0]}</span><small>{it[1]}</small></div>'
                                                   for it in items) + "</div>", unsafe_allow_html=True)


def alert_rows(alerts: list[dict], limit: int | None = None) -> None:
    if not alerts:
        st.markdown('<div class="da-alert"><strong>No alert at this forecast</strong><span>Nothing on the road reaches an alert threshold.</span></div>', unsafe_allow_html=True)
    for a in alerts[:limit]:
        lv = LEVEL[level_of(a)]
        ver = {True: " Dust followed within the hour.", False: " No dust followed.", None: ""}.get(a.get("verified"), "")
        st.markdown(f'<div class="da-alert" style="border-left-color:{lv["colour"]}"><strong>{short(a["segment"])}</strong>'
                    f'<span>{lv["name"]}, {when(a)}. Chance {a["p_max"]:.0%}.{" Held over." if a.get("held") else ""}{ver}</span></div>', unsafe_allow_html=True)


# ---------------------------------------------------------------- figures
def _layout(fig, height: int, **kw):
    fig.update_layout(height=height, margin=kw.pop("margin", dict(l=8, r=8, t=8, b=8)), paper_bgcolor=PANEL, plot_bgcolor=PANEL,
                      font=dict(family="Inter, Arial, sans-serif", size=12, color=INK), hoverlabel=dict(font_size=12, bgcolor="#1D1611", font_color=INK),
                      showlegend=kw.pop("showlegend", False))
    fig.update_layout(**kw)
    return fig


PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "toImage"], "scrollZoom": True}


@st.cache_data(show_spinner=False, max_entries=400)
def _overlay(name: str, stamp: str, k: int, layer: str, li: int, _pack: Pack) -> str:
    """The grid as a PNG data address for the map (north up). Chance uses the RAMP; satellite and gate are opaque."""
    from PIL import Image
    if layer == "Satellite":
        img = np.dstack([_pack.rgb(k), np.full(_pack.shape, 255, np.uint8)])
    else:
        v = _pack.gate(k) if layer == "Ground" else _pack.probs(k)[li]
        ramp = [(0.0, (124, 192, 232, 0)), (0.35, (124, 192, 232, 60)), (1.0, (124, 192, 232, 215))] if layer == "Ground" else RAMP
        xs = [r[0] for r in ramp]
        img = np.dstack([np.interp(v, xs, [r[1][c] for r in ramp]) for c in range(4)]).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img[::-1], "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


# State outlines for the map (longitude, latitude), simplified by hand: context lines, not survey data.
ARIZONA = [(-114.81, 32.49), (-111.07, 31.33), (-109.05, 31.33), (-109.05, 37.0), (-114.05, 37.0), (-114.05, 36.1), (-114.74, 36.1),
           (-114.57, 35.2), (-114.63, 34.87), (-114.14, 34.3), (-114.43, 34.0), (-114.72, 33.4), (-114.5, 33.0), (-114.72, 32.72), (-114.81, 32.49)]
NEW_MEXICO = [(-109.05, 31.33), (-108.21, 31.33), (-108.21, 31.78), (-106.53, 31.78), (-106.62, 32.0), (-103.06, 32.0), (-103.04, 37.0), (-109.05, 37.0)]
PLACES = [("Arizona", -112.6, 35.3), ("New Mexico", -106.3, 35.0), ("Mexico", -111.6, 30.85), ("Texas", -104.4, 31.2)]


def corridor_map(pack: Pack, k: int, layer: str = "Chance", li: int = 1, mine: list[int] | None = None, height: int = 520,
                 truth: bool = False, focus: bool = False):
    """Interactive map of the forecast area: the chosen layer, state lines, Interstate 10 coloured by alert state
    (hover a segment for its chance at each lead) and the airport weather stations (red = reporting dust now).
    Drawn on plain axes with the pack's own grid, so it needs no map service."""
    import plotly.graph_objects as go
    road = np.asarray(pack.meta["road"], float)
    states = pack.segment_state(k)
    lon0, lon1, lat0, lat1 = pack.extent
    fig = go.Figure()
    stamp = str(pack.t0(0)) + str(len(pack))
    fig.add_layout_image(source=_overlay(pack.meta["name"], stamp, k, layer, li, pack), xref="x", yref="y", x=lon0, y=lat1,
                         sizex=lon1 - lon0, sizey=lat1 - lat0, sizing="stretch", layer="below")
    dark = layer == "Satellite"
    for outline in (ARIZONA, NEW_MEXICO):
        fig.add_trace(go.Scatter(x=[q[0] for q in outline], y=[q[1] for q in outline], mode="lines", hoverinfo="skip",
                                 line=dict(color="#FFFFFF" if dark else "#8A7760", width=1.2)))
    fig.add_trace(go.Scatter(x=[q[1] for q in PLACES], y=[q[2] for q in PLACES], text=[q[0] for q in PLACES], mode="text", hoverinfo="skip", visible=not focus,
                             textfont=dict(size=12, color="#FFFFFF" if dark else "#8A7760")))
    fig.add_trace(go.Scatter(x=road[:, 0], y=road[:, 1], mode="lines", line=dict(color="#0F0B08", width=9), hoverinfo="skip"))
    for n, s in enumerate(states):
        lv = LEVEL[level_of(s["alert"])]
        a = s["alert"]
        tip = (f"<b>{short(s['segment'])}</b><br>{lv['name']}" + (f", {when(a)}" if a else "") + "<br>"
               + "<br>".join(f"{l} min ahead: {q:.0%}" for l, q in zip(pack.leads, s["p"])) + "<extra></extra>")
        fig.add_trace(go.Scatter(x=np.linspace(road[n, 0], road[n + 1, 0], 6), y=np.linspace(road[n, 1], road[n + 1, 1], 6), mode="lines",
                                 line=dict(width=7 if (mine and n in mine) else 5, color=lv["colour"] if a else "#CDBFA8"), hovertemplate=tip))
    if mine:
        fig.add_trace(go.Scatter(x=[road[mine[0], 0], road[mine[-1] + 1, 0]], y=[road[mine[0], 1], road[mine[-1] + 1, 1]], mode="markers",
                                 marker=dict(size=13, color="#FFFFFF", line=dict(color=BLUE, width=3)), hoverinfo="skip"))
    xy, now, y = pack.stations(k)
    if len(xy):
        if truth and y.shape[1] > li and (y[:, li] == 1).any():
            m = y[:, li] == 1
            fig.add_trace(go.Scatter(x=xy[m, 0], y=xy[m, 1], mode="markers", marker=dict(size=21, color="rgba(111,211,154,0.25)", line=dict(color=GREEN, width=1.5)),
                                     hovertemplate=f"Reported dust {pack.leads[li]} min after this forecast<extra></extra>"))
        for mask, colour, size, label in ((now == -1, "#8A7760", 5, "reports no dust"), (now == 1, RED, 12, "reports dust now")):
            if mask.any():
                fig.add_trace(go.Scatter(x=xy[mask, 0], y=xy[mask, 1], mode="markers", marker=dict(size=size, color=colour, line=dict(color="#17110D", width=1)),
                                         hovertemplate=f"Airport weather station<br>{label}<extra></extra>"))
    towns = pack.meta["towns"]
    pick = sorted({mine[0], mine[-1] + 1}) if (focus and mine) else [1, 4, 11, 15, 18, 22, 24]
    fig.add_trace(go.Scatter(x=road[pick, 0], y=road[pick, 1] + (0.07 if focus else 0.17), mode="text", text=[towns[q] for q in pick],
                             textfont=dict(size=11, color=INK), hoverinfo="skip"))
    if focus and mine:                 # the driver's map: zoom to the chosen stretch with room around it
        xs, ys = road[mine[0]:mine[-1] + 2, 0], road[mine[0]:mine[-1] + 2, 1]
        half = max(xs.max() - xs.min(), (ys.max() - ys.min()) * 1.6, 0.9) / 2 + 0.55
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        lon0, lon1, lat0, lat1 = cx - half, cx + half, cy - half / 1.6, cy + half / 1.6
    fig.update_xaxes(range=[lon0, lon1], showgrid=False, zeroline=False, ticks="outside", ticksuffix="\u00b0", dtick=2, tickfont=dict(size=10, color=MUTED), constrain="domain")
    fig.update_yaxes(range=[lat0, lat1], showgrid=False, zeroline=False, ticks="outside", ticksuffix="\u00b0", dtick=1, tickfont=dict(size=10, color=MUTED),
                     scaleanchor="x", scaleratio=1.19, constrain="domain")
    return _layout(fig, height, margin=dict(l=4, r=4, t=4, b=4), plot_bgcolor="#17110D", dragmode="pan")


def timeline(pack: Pack, k: int, li: int, height: int = 430):
    """The corridor over the whole run: road segments west (top) to east, forecast times left to right, colour = chance
    of dust at the chosen lead. Squares mark the alerts shown; the vertical line is the forecast in view."""
    import plotly.graph_objects as go
    n = len(pack)
    z = pack.a["road_p"][:, li, :].astype(np.float32).T / 255.0
    x = [local(pack.t0(t)) for t in range(n)]
    ylab = [short(s) for s in pack.segments]
    fig = go.Figure(go.Heatmap(z=z, x=x, y=ylab, zmin=0, zmax=1, colorscale=SCALE, xgap=1, ygap=1,
                               colorbar=dict(title=dict(text="Chance", side="right"), tickformat=".0%", thickness=10, len=0.8, outlinewidth=0),
                               hovertemplate="%{y}<br>%{x|%-I:%M %p}<br>Chance of dust: %{z:.0%}<extra></extra>"))
    for tier, colour, name in (("nearby", "#FFFFFF", "Alert shown: dust nearby"), ("new_storm", BLUE, "Alert shown: dust possible")):
        xs, ys = [], []
        for t in range(n):
            for a in pack.alerts(t):
                if (a.get("tier") == "new_storm") == (tier == "new_storm"):
                    xs.append(x[t]); ys.append(short(a["segment"]))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name, hoverinfo="skip",
                                 marker=dict(symbol="square-open" if tier == "new_storm" else "square", size=7, color=colour, line=dict(width=1.4, color=colour))))
    fig.add_vline(x=x[k], line=dict(color=INK, width=2, dash="dot"))
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10.5), ticks="", showgrid=False)
    fig.update_xaxes(tickformat="%-I:%M %p", ticks="outside", showgrid=False, title=dict(text="Forecast time (Arizona)", font=dict(size=11, color=MUTED)))
    return _layout(fig, height, margin=dict(l=8, r=8, t=30, b=8), showlegend=True,
                   legend=dict(orientation="h", y=1.07, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"))


def _near_segment(pack: Pack, t: int, seg: int, radius_km: float = 50.0) -> np.ndarray:
    xy, now, _ = pack.stations(t)
    road = np.asarray(pack.meta["road"], float)
    mid = (road[seg] + road[seg + 1]) / 2
    if not len(xy):
        return now[:0]
    return now[np.hypot((xy[:, 0] - mid[0]) * 93.0, (xy[:, 1] - mid[1]) * 111.0) <= radius_km]


def segment_chart(pack: Pack, seg: int, k: int, height: int = 330, what_if: float | None = None):
    """One road segment through the run: chance of dust at each lead, the alert threshold in force, when an alert was
    shown (shaded) and when a station within 50 km actually reported dust (red ticks along the bottom)."""
    import plotly.graph_objects as go
    n = len(pack)
    x = [local(pack.t0(t)) for t in range(n)]
    fig = go.Figure()
    name = pack.segments[seg]
    on = [any(a["segment"] == name for a in pack.alerts(t)) for t in range(n)]
    step = dt.timedelta(minutes=pack.meta.get("step_min", 10))
    t = 0
    while t < n:
        if on[t]:
            e = t
            while e + 1 < n and on[e + 1]:
                e += 1
            fig.add_vrect(x0=x[t] - step / 2, x1=x[e] + step / 2, fillcolor=AMBER, opacity=0.22, line_width=0)
            t = e
        t += 1
    for li, lead in enumerate(pack.leads):
        fig.add_trace(go.Scatter(x=x, y=pack.a["road_p"][:, li, seg] / 255.0, mode="lines", name=f"{lead} min ahead",
                                 line=dict(color=LEAD_COLOURS[li % 3], width=2.4 if li == 0 else 1.8),
                                 hovertemplate=f"{lead} min ahead: " + "%{y:.0%}<extra></extra>"))
    seen = [x[t] for t in range(n) if (_near_segment(pack, t, seg) == 1).any()]
    if seen:
        fig.add_trace(go.Scatter(x=seen, y=[-0.045] * len(seen), mode="markers", name="Station within 50 km reports dust",
                                 marker=dict(symbol="line-ns", size=9, line=dict(width=2.2, color=RED)), hoverinfo="skip"))
    for key, label in (("nearby", "alert level, dust nearby"), ("new_storm", "alert level, dust possible")):
        thr = pack.meta.get("tiers", {}).get(key, {}).get("thresholds")
        if thr:
            fig.add_hline(y=thr[0], line=dict(color=MUTED, width=1, dash="dot"), annotation_text=label, annotation_position="top left",
                          annotation_font=dict(size=10, color=MUTED))
    if what_if is not None:
        fig.add_hline(y=what_if, line=dict(color=BLUE, width=1.2, dash="dash"), annotation_text="what-if", annotation_position="bottom right",
                      annotation_font=dict(size=10, color=BLUE))
    fig.add_vline(x=x[k], line=dict(color=INK, width=2, dash="dot"))
    fig.update_yaxes(range=[-0.09, 1.02], tickformat=".0%", gridcolor=GRID, zeroline=False, title=None)
    fig.update_xaxes(tickformat="%-I:%M %p", showgrid=False, ticks="outside")
    return _layout(fig, height, margin=dict(l=8, r=8, t=34, b=8), showlegend=True, hovermode="x unified",
                   legend=dict(orientation="h", y=1.13, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"))


def stations_chart(pack: Pack, k: int, height: int = 150):
    """How many airport stations in the domain reported dust at each forecast time."""
    import plotly.graph_objects as go
    n = len(pack)
    x = [local(pack.t0(t)) for t in range(n)]
    cnt = [int((pack.stations(t)[1] == 1).sum()) for t in range(n)]
    fig = go.Figure(go.Bar(x=x, y=cnt, marker_color=[BLUE if t == k else "#6E8799" for t in range(n)],
                           hovertemplate="%{x|%-I:%M %p}: %{y} stations report dust<extra></extra>"))
    fig.update_yaxes(rangemode="tozero", dtick=max(1, (max(cnt) + 3) // 4), gridcolor=GRID, title=None)
    fig.update_xaxes(tickformat="%-I:%M %p", showgrid=False)
    return _layout(fig, height, bargap=0.15)


def scorecard(pack: Pack) -> dict:
    """Segment-alerts over the whole run by tier: shown, checkable (a station within 50 km reported), followed by dust."""
    tot = {"nearby": [0, 0, 0], "new_storm": [0, 0, 0]}
    for t in range(len(pack)):
        for a in pack.verify(t):
            r = tot["new_storm" if a.get("tier") == "new_storm" else "nearby"]
            r[0] += 1
            if a["verified"] is not None:
                r[1] += 1; r[2] += int(a["verified"])
    return tot


def scorecard_chart(pack: Pack, tot: dict, height: int = 210):
    """This storm against the reliability measured on all 2025 storms, per tier."""
    import plotly.graph_objects as go
    rows, storm, ref, text = [], [], [], []
    for key, name in (("nearby", "Dust nearby"), ("new_storm", "Dust possible")):
        shown, chk, ok = tot[key]
        rows.append(name); storm.append(ok / chk if chk else None); text.append(f"{ok} of {chk}" if chk else "none to check")
        ref.append(pack.meta.get("tiers", {}).get(key, {}).get("hit_rate"))
    fig = go.Figure()
    fig.add_trace(go.Bar(y=rows, x=storm, orientation="h", name="This storm", marker_color=AMBER, text=text, textposition="outside",
                         hovertemplate="%{y}, this storm: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Bar(y=rows, x=ref, orientation="h", name="All 2025 storms", marker_color="#6E8799",
                         text=[f"{v:.0%}" if v else "" for v in ref], textposition="outside", hovertemplate="%{y}, all 2025 storms: %{x:.0%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.18], tickformat=".0%", gridcolor=GRID, title=dict(text="Alerts followed by dust within the hour", font=dict(size=11, color=MUTED)))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height, margin=dict(l=8, r=8, t=30, b=8), barmode="group", bargap=0.3, showlegend=True,
                   legend=dict(orientation="h", y=1.2, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"))


def strip(pack: Pack, k: int, mine: list[int], height: int = 120):
    """Interstate 10 as a straight line, west to east: one block per segment, coloured by alert state; the driver's
    stretch is bracketed. Hover a block for its name and chance."""
    import plotly.graph_objects as go
    states = pack.segment_state(k)
    towns = pack.meta["towns"]
    fig = go.Figure()
    for n, s in enumerate(states):
        lv = LEVEL[level_of(s["alert"])]
        fig.add_trace(go.Bar(x=[1], y=[0], base=n, orientation="h", marker=dict(color=lv["colour"] if s["alert"] else "#4D3A28", line=dict(color=PANEL, width=2)),
                             hovertemplate=f"<b>{short(s['segment'])}</b><br>{lv['name']}<br>" + "<br>".join(f"+{l} min: {p:.0%}" for l, p in zip(pack.leads, s["p"])) + "<extra></extra>"))
    if mine:
        fig.add_shape(type="rect", x0=mine[0], x1=mine[-1] + 1, y0=-0.62, y1=0.62, line=dict(color=BLUE, width=3), fillcolor="rgba(0,0,0,0)")
    pick = [0, 4, 11, 18, 24]
    fig.update_xaxes(range=[-0.2, len(states) + 0.2], tickvals=pick, ticktext=[towns[p].split(" (")[0] for p in pick], ticks="outside",
                     showgrid=False, fixedrange=True, tickfont=dict(size=11))
    fig.update_yaxes(visible=False, range=[-0.75, 0.75], fixedrange=True)
    return _layout(fig, height, barmode="overlay", margin=dict(l=10, r=10, t=6, b=6))


# ---------------------------------------------------------------- image panels
def _hex(c: str) -> tuple[int, int, int]:
    c = c.lstrip("#")
    return tuple(int(c[q:q + 2], 16) for q in (0, 2, 4))


@st.cache_data(show_spinner=False, max_entries=1500)
def _thumb(name: str, run: str, k: int, layer: str, li: int, truth: bool, width: int, _pack: Pack) -> bytes:
    from PIL import Image, ImageDraw
    p = _pack
    S = 2                                             # draw at twice the size, then shrink: smooth lines
    W, H = width * S, int(width * S / 1.68)           # 12 degrees of longitude by 6 of latitude at 33 N
    lon0, lon1, lat0, lat1 = p.extent
    xy = lambda lon, lat: ((lon - lon0) / (lon1 - lon0) * W, (lat1 - lat) / (lat1 - lat0) * H)   # noqa: E731
    if layer == "Satellite":
        img = Image.fromarray(p.rgb(k)[::-1]).convert("RGB").resize((W, H), Image.BILINEAR)
    else:
        v = p.gate(k) if layer == "Ground" else p.probs(k)[li]
        ramp = [(0.0, (124, 192, 232, 0)), (0.35, (124, 192, 232, 60)), (1.0, (124, 192, 232, 230))] if layer == "Ground" else RAMP
        xs = [r[0] for r in ramp]
        rgba = np.dstack([np.interp(v, xs, [r[1][c] for r in ramp]) for c in range(4)]).astype(np.uint8)
        img = Image.new("RGB", (W, H), _hex("#17110D"))
        img.paste(Image.fromarray(rgba[::-1], "RGBA").resize((W, H), Image.BILINEAR), (0, 0), Image.fromarray(rgba[::-1, :, 3]).resize((W, H), Image.BILINEAR))
    d = ImageDraw.Draw(img, "RGBA")
    edge = (255, 255, 255, 150) if layer == "Satellite" else (138, 119, 96, 255)
    for outline in (ARIZONA, NEW_MEXICO):
        d.line([xy(*q) for q in outline], fill=edge, width=S)
    road = np.asarray(p.meta["road"], float)
    d.line([xy(*q) for q in road], fill=(15, 11, 8, 255), width=5 * S, joint="curve")
    for n, s_ in enumerate(p.segment_state(k)):
        a = s_["alert"]
        d.line([xy(*road[n]), xy(*road[n + 1])], fill=_hex(LEVEL[level_of(a)]["colour"]) + (255,) if a else (205, 191, 168, 255), width=3 * S)
    pts, now, y = p.stations(k)
    for (lon, lat), nw in zip(pts, now):
        if nw == 1:
            cx, cy = xy(lon, lat)
            d.ellipse([cx - 5 * S, cy - 5 * S, cx + 5 * S, cy + 5 * S], fill=_hex(RED) + (255,), outline=(255, 255, 255, 255), width=S)
    if truth and len(pts) and y.shape[1] > li:
        for (lon, lat), hit in zip(pts, y[:, li] == 1):
            if hit:
                cx, cy = xy(lon, lat)
                d.ellipse([cx - 9 * S, cy - 9 * S, cx + 9 * S, cy + 9 * S], outline=_hex(GREEN) + (255,), width=2 * S)
    buf = io.BytesIO()
    img.resize((width, H // S), Image.LANCZOS).save(buf, "PNG")
    return buf.getvalue()


def thumb(pack: Pack, k: int, layer: str = "Chance", li: int = 1, truth: bool = False, width: int = 560) -> bytes:
    """One image panel as PNG bytes: the layer (Chance at lead index li, Satellite, or Ground), state lines, Interstate 10
    coloured by the alerts in force at forecast k, stations reporting dust (red), and with truth=True green rings on
    the stations that reported dust at that lead."""
    return _thumb(pack.meta["name"], str(pack.t0(0)) + str(len(pack)), k, layer, li, truth, width, pack)


def event_log(pack: Pack, k: int) -> list[tuple[str, str, str]]:
    """Alert history up to forecast k, newest first: (clock time, colour, text) for every switch-on and release."""
    out, prev = [], {}
    for t in range(k + 1):
        cur = {a["segment"]: a for a in pack.alerts(t)}
        for seg, a in cur.items():
            if seg not in prev:
                out.append((clock(pack.t0(t)), LEVEL[level_of(a)]["colour"], f"{LEVEL[level_of(a)]['name']} on: {short(seg)}, {a['p_max']:.0%}, {when(a)}"))
            elif level_of(a) != level_of(prev[seg]):
                out.append((clock(pack.t0(t)), LEVEL[level_of(a)]["colour"], f"Changed to {LEVEL[level_of(a)]['name'].lower()}: {short(seg)}"))
        for seg in prev:
            if seg not in cur:
                out.append((clock(pack.t0(t)), IDLE, f"Released: {short(seg)}"))
        prev = cur
    return out[::-1]


def log_html(rows: list[tuple[str, str, str]], limit: int = 40) -> str:
    if not rows:
        return '<div class="da-body da-log"><div>No alert has been issued so far in this run.</div></div>'
    return '<div class="da-body da-log">' + "".join(f'<div><b>{t}</b><span class="dot" style="background:{c}; width:8px; height:8px"></span>{x}</div>' for t, c, x in rows[:limit]) + "</div>"
