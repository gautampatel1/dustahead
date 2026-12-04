"""Shared by the two apps: where the forecast packs are, how they are loaded, the look, and every figure.

The apps read forecast packs only (dustahead/app/pack.py): replay packs of past storms from the folder `app_data`
(or the folder in the environment variable DUSTAHEAD_PACKS) and, when there is one, the live feed `live.npz` - a local
file, or a web address in the environment variable DUSTAHEAD_LIVE_URL when the apps run on a public host and the model
runs elsewhere. Nothing here imports torch.

Look: a road-weather operations board. Headings are set in Overpass, the open typeface drawn from United States
highway signs; the status colours are the ones drivers already know from the road (warning yellow, stop red, guide
green). The figures are interactive (Plotly): hover for values, scroll to zoom, double-click to reset.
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

INK, SLATE, PAPER, PANEL, RULE, MUTED = "#14212B", "#22333F", "#F3F5F6", "#FFFFFF", "#CCD4D9", "#5B6B76"
RED, AMBER, GREEN, BLUE, IDLE = "#C8102E", "#F2A900", "#0B6B45", "#1F6FB2", "#AEB8BF"
LEAD_COLOURS = ["#14212B", "#1F6FB2", "#8FB8DA"]         # +15, +30, +60 min: nearer lead = darker line
DISCLAIMER = ("DustAhead is a research prototype from a Northeastern University course project. It is not an official "
              "warning and does not replace the National Weather Service. When a Dust Storm Warning is in effect, follow it.")
# chance of dust -> colour for the map overlay and the corridor timeline (clear below 10 %)
RAMP = [(0.00, (242, 169, 0, 0)), (0.10, (242, 169, 0, 0)), (0.30, (242, 169, 0, 150)), (0.50, (232, 106, 16, 200)),
        (0.80, (200, 16, 46, 225)), (1.00, (110, 12, 60, 240))]
SCALE = [[0.0, "#FFFFFF"], [0.10, "#FFFFFF"], [0.30, "#F9D67A"], [0.50, "#EE8A2A"], [0.80, "#C8102E"], [1.0, "#6E0C3C"]]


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
    @import url('https://fonts.googleapis.com/css2?family=Overpass:wght@500;700;800&family=Public+Sans:wght@400;500;600&display=swap');
    html, body, [data-testid="stAppViewContainer"], .stMarkdown, p, li, label, input, button {{font-family:'Public Sans', system-ui, sans-serif;}}
    h1, h2, h3, h4, .da-num, .da-sign, .da-bar b {{font-family:'Overpass', 'Public Sans', sans-serif;}}
    [data-testid="stHeader"] {{background: transparent;}}
    #MainMenu, footer {{visibility:hidden;}}
    .block-container {{padding-top:1.1rem; padding-bottom:3rem; max-width:1500px;}}
    h2 {{font-size:1.18rem !important; font-weight:700 !important; margin:1.5rem 0 .15rem 0 !important; padding:0 !important; letter-spacing:0;}}
    .da-bar {{background:{INK}; color:#fff; padding:13px 20px; margin:0 0 14px 0; display:flex; flex-wrap:wrap; gap:6px 28px;
              align-items:baseline; border-bottom:4px solid {AMBER};}}
    .da-bar b {{font-size:1.28rem; font-weight:800; letter-spacing:.01em;}}
    .da-bar span {{font-size:.92rem; color:#D6DEE3;}}
    .da-bar .state {{margin-left:auto; color:#fff; font-weight:600;}}
    .da-bar .dot {{display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; background:{IDLE};}}
    .da-bar .dot.live {{background:#3DDC84;}} .da-bar .dot.stale {{background:{RED};}}
    .da-lede {{font-size:1.08rem; line-height:1.45; max-width:68ch; margin:2px 0 12px 0;}}
    .da-note {{color:{MUTED}; font-size:.86rem; line-height:1.45; max-width:95ch; margin:.1rem 0 .5rem 0;}}
    .da-facts {{display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:0; border-top:2px solid {INK};
                border-bottom:1px solid {RULE}; background:{PANEL}; margin:0 0 14px 0;}}
    .da-facts div {{padding:10px 16px 9px 16px; border-right:1px solid {RULE};}}
    .da-facts div:last-child {{border-right:0;}}
    .da-facts .da-num {{font-size:1.75rem; font-weight:700; line-height:1.1; font-variant-numeric:tabular-nums;}}
    .da-facts small {{display:block; color:{MUTED}; font-size:.82rem; line-height:1.3; margin-top:2px;}}
    .da-alert {{background:{PANEL}; border-left:6px solid {IDLE}; padding:8px 12px 9px 12px; margin:0 0 6px 0; border-bottom:1px solid {RULE};}}
    .da-alert strong {{display:block; font-size:.98rem;}}
    .da-alert span {{color:{MUTED}; font-size:.86rem;}}
    .da-sign {{background:#0F1419; color:{AMBER}; border:3px solid #2B343B; border-radius:6px; padding:20px 22px 18px 22px; margin:0 0 12px 0;}}
    .da-sign .where {{font-family:'Public Sans', sans-serif; color:#C7D0D6; font-size:.95rem; margin-bottom:6px;}}
    .da-sign .msg {{font-size:2.05rem; font-weight:800; line-height:1.12; letter-spacing:.01em;}}
    .da-sign.clear .msg {{color:#7BE0A6;}} .da-sign.nearby .msg {{color:#FF6B5E;}}
    .da-do {{font-size:1.05rem; line-height:1.5; max-width:60ch; margin:0 0 4px 0;}}
    .da-foot {{color:{MUTED}; font-size:.84rem; line-height:1.45; margin-top:28px; padding-top:10px; border-top:1px solid {RULE}; max-width:95ch;}}
    [data-testid="stPlotlyChart"] {{background:{PANEL}; border:1px solid {RULE};}}
    @media (max-width: 640px) {{ .da-bar .state {{margin-left:0;}} .da-sign .msg {{font-size:1.7rem;}} }}
    </style>""", unsafe_allow_html=True)


def header(title: str, pack: Pack, k: int, is_live: bool, stale: bool) -> None:
    dot = "stale" if stale else "live" if is_live else ""
    state = "Live feed stopped" if stale else "Live" if is_live else "Replay of " + pack.meta["title"]
    st.markdown(f'<div class="da-bar"><b>{title}</b><span>Forecast made {fmt_time(pack.t0(k))}</span>'
                f'<span class="state"><i class="dot {dot}"></i>{state}</span></div>', unsafe_allow_html=True)


def facts(items: list[tuple[str, str]]) -> None:
    st.markdown('<div class="da-facts">' + "".join(f'<div><span class="da-num">{v}</span><small>{label}</small></div>' for v, label in items)
                + "</div>", unsafe_allow_html=True)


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
                      font=dict(family="Public Sans, sans-serif", size=12, color=INK), hoverlabel=dict(font_size=12, bgcolor="#fff"),
                      showlegend=kw.pop("showlegend", False))
    fig.update_layout(**kw)
    return fig


PLOT_CFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "toImage"], "scrollZoom": True}


@st.cache_data(show_spinner=False, max_entries=400)
def _overlay(name: str, stamp: str, k: int, layer: str, li: int, _pack: Pack) -> str:
    """The grid as a PNG data address for the map (north up). Chance uses the RAMP; satellite and gate are opaque."""
    from PIL import Image
    if layer == "Satellite":
        img = np.dstack([_pack.rgb(k), np.full(_pack.shape, 215, np.uint8)])
    else:
        v = _pack.gate(k) if layer == "Ground" else _pack.probs(k)[li]
        ramp = [(0.0, (255, 255, 255, 0)), (0.35, (214, 182, 122, 110)), (1.0, (122, 72, 20, 200))] if layer == "Ground" else RAMP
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
                                 line=dict(color="#FFFFFF" if dark else "#8C9AA4", width=1.2)))
    fig.add_trace(go.Scatter(x=[q[1] for q in PLACES], y=[q[2] for q in PLACES], text=[q[0] for q in PLACES], mode="text", hoverinfo="skip", visible=not focus,
                             textfont=dict(size=12, color="#FFFFFF" if dark else "#8C9AA4")))
    fig.add_trace(go.Scatter(x=road[:, 0], y=road[:, 1], mode="lines", line=dict(color="#FFFFFF", width=9), hoverinfo="skip"))
    for n, s in enumerate(states):
        lv = LEVEL[level_of(s["alert"])]
        a = s["alert"]
        tip = (f"<b>{short(s['segment'])}</b><br>{lv['name']}" + (f", {when(a)}" if a else "") + "<br>"
               + "<br>".join(f"{l} min ahead: {q:.0%}" for l, q in zip(pack.leads, s["p"])) + "<extra></extra>")
        fig.add_trace(go.Scatter(x=np.linspace(road[n, 0], road[n + 1, 0], 6), y=np.linspace(road[n, 1], road[n + 1, 1], 6), mode="lines",
                                 line=dict(width=7 if (mine and n in mine) else 5, color=lv["colour"] if a else "#3C4A54"), hovertemplate=tip))
    if mine:
        fig.add_trace(go.Scatter(x=[road[mine[0], 0], road[mine[-1] + 1, 0]], y=[road[mine[0], 1], road[mine[-1] + 1, 1]], mode="markers",
                                 marker=dict(size=13, color="#FFFFFF", line=dict(color=BLUE, width=3)), hoverinfo="skip"))
    xy, now, y = pack.stations(k)
    if len(xy):
        if truth and y.shape[1] > li and (y[:, li] == 1).any():
            m = y[:, li] == 1
            fig.add_trace(go.Scatter(x=xy[m, 0], y=xy[m, 1], mode="markers", marker=dict(size=21, color="rgba(11,107,69,0.25)", line=dict(color=GREEN, width=1.5)),
                                     hovertemplate=f"Reported dust {pack.leads[li]} min after this forecast<extra></extra>"))
        for mask, colour, size, label in ((now == -1, "#6F7E88", 5, "reports no dust"), (now == 1, RED, 12, "reports dust now")):
            if mask.any():
                fig.add_trace(go.Scatter(x=xy[mask, 0], y=xy[mask, 1], mode="markers", marker=dict(size=size, color=colour, line=dict(color="#fff", width=1)),
                                         hovertemplate=f"Airport weather station<br>{label}<extra></extra>"))
    towns = pack.meta["towns"]
    pick = sorted({mine[0], mine[-1] + 1}) if (focus and mine) else [1, 4, 11, 15, 18, 22, 24]
    fig.add_trace(go.Scatter(x=road[pick, 0], y=road[pick, 1] + (0.07 if focus else 0.17), mode="text", text=[towns[q] for q in pick],
                             textfont=dict(size=11, color="#FFFFFF" if dark else INK), hoverinfo="skip"))
    if focus and mine:                 # the driver's map: zoom to the chosen stretch with room around it
        xs, ys = road[mine[0]:mine[-1] + 2, 0], road[mine[0]:mine[-1] + 2, 1]
        half = max(xs.max() - xs.min(), (ys.max() - ys.min()) * 1.6, 0.9) / 2 + 0.55
        cx, cy = (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2
        lon0, lon1, lat0, lat1 = cx - half, cx + half, cy - half / 1.6, cy + half / 1.6
    fig.update_xaxes(range=[lon0, lon1], showgrid=False, zeroline=False, ticks="outside", ticksuffix="\u00b0", dtick=2, tickfont=dict(size=10, color=MUTED), constrain="domain")
    fig.update_yaxes(range=[lat0, lat1], showgrid=False, zeroline=False, ticks="outside", ticksuffix="\u00b0", dtick=1, tickfont=dict(size=10, color=MUTED),
                     scaleanchor="x", scaleratio=1.19, constrain="domain")
    return _layout(fig, height, margin=dict(l=4, r=4, t=4, b=4), plot_bgcolor="#E9EEF1" if not dark else "#1B242B", dragmode="pan")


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
    for tier, colour, name in (("nearby", RED, "Alert shown: dust nearby"), ("new_storm", INK, "Alert shown: dust possible")):
        xs, ys = [], []
        for t in range(n):
            for a in pack.alerts(t):
                if (a.get("tier") == "new_storm") == (tier == "new_storm"):
                    xs.append(x[t]); ys.append(short(a["segment"]))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name, hoverinfo="skip",
                                 marker=dict(symbol="square-open" if tier == "new_storm" else "square", size=7, color=colour, line=dict(width=1.4, color=colour))))
    fig.add_vline(x=x[k], line=dict(color=BLUE, width=2))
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


def segment_chart(pack: Pack, seg: int, k: int, height: int = 330):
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
            fig.add_vrect(x0=x[t] - step / 2, x1=x[e] + step / 2, fillcolor=AMBER, opacity=0.16, line_width=0)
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
    fig.add_vline(x=x[k], line=dict(color=BLUE, width=2))
    fig.update_yaxes(range=[-0.09, 1.02], tickformat=".0%", gridcolor="#E7ECEF", zeroline=False, title=None)
    fig.update_xaxes(tickformat="%-I:%M %p", showgrid=False, ticks="outside")
    return _layout(fig, height, margin=dict(l=8, r=8, t=34, b=8), showlegend=True, hovermode="x unified",
                   legend=dict(orientation="h", y=1.13, x=0, font=dict(size=11), bgcolor="rgba(0,0,0,0)"))


def stations_chart(pack: Pack, k: int, height: int = 150):
    """How many airport stations in the domain reported dust at each forecast time."""
    import plotly.graph_objects as go
    n = len(pack)
    x = [local(pack.t0(t)) for t in range(n)]
    cnt = [int((pack.stations(t)[1] == 1).sum()) for t in range(n)]
    fig = go.Figure(go.Bar(x=x, y=cnt, marker_color=[BLUE if t == k else "#9FB2BF" for t in range(n)],
                           hovertemplate="%{x|%-I:%M %p}: %{y} stations report dust<extra></extra>"))
    fig.update_yaxes(rangemode="tozero", dtick=max(1, (max(cnt) + 3) // 4), gridcolor="#E7ECEF", title=None)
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
    fig.add_trace(go.Bar(y=rows, x=storm, orientation="h", name="This storm", marker_color=INK, text=text, textposition="outside",
                         hovertemplate="%{y}, this storm: %{x:.0%}<extra></extra>"))
    fig.add_trace(go.Bar(y=rows, x=ref, orientation="h", name="All 2025 storms", marker_color="#9FB2BF",
                         text=[f"{v:.0%}" if v else "" for v in ref], textposition="outside", hovertemplate="%{y}, all 2025 storms: %{x:.0%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.18], tickformat=".0%", gridcolor="#E7ECEF", title=dict(text="Alerts followed by dust within the hour", font=dict(size=11, color=MUTED)))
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
        fig.add_trace(go.Bar(x=[1], y=[0], base=n, orientation="h", marker=dict(color=lv["colour"] if s["alert"] else "#D5DCE1", line=dict(color="#fff", width=2)),
                             hovertemplate=f"<b>{short(s['segment'])}</b><br>{lv['name']}<br>" + "<br>".join(f"+{l} min: {p:.0%}" for l, p in zip(pack.leads, s["p"])) + "<extra></extra>"))
    if mine:
        fig.add_shape(type="rect", x0=mine[0], x1=mine[-1] + 1, y0=-0.62, y1=0.62, line=dict(color=BLUE, width=3), fillcolor="rgba(0,0,0,0)")
    pick = [0, 4, 11, 18, 24]
    fig.update_xaxes(range=[-0.2, len(states) + 0.2], tickvals=pick, ticktext=[towns[p].split(" (")[0] for p in pick], ticks="outside",
                     showgrid=False, fixedrange=True, tickfont=dict(size=11))
    fig.update_yaxes(visible=False, range=[-0.75, 0.75], fixedrange=True)
    return _layout(fig, height, barmode="overlay", margin=dict(l=10, r=10, t=6, b=6))
