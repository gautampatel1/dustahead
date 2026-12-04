"""Shared by the two apps: where the forecast packs are, how they are loaded, the map, and the alert wording.

The apps read forecast packs only (dustahead/app/pack.py): replay packs of past storms from the folder `app_data`
(or the folder in the environment variable DUSTAHEAD_PACKS) and, when there is one, the live feed `live.npz` - a local
file, or a web address in the environment variable DUSTAHEAD_LIVE_URL when the apps run on a public host and the model
runs elsewhere. Nothing here imports torch.
"""
from __future__ import annotations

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
BG, INK, MUTED = "#14110F", "#F3EDE4", "#A89F93"
RED, AMBER, GREEN = "#E5484D", "#E8A33D", "#3FA66B"
DISCLAIMER = ("A research prototype from a Northeastern University course project. It is not an official warning and "
              "does not replace the National Weather Service: when a Dust Storm Warning is in effect, follow it.")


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
            return None, "No live feed is connected. Showing past storms only."
    except Exception as e:  # noqa: BLE001
        return None, f"The live feed could not be read ({type(e).__name__}). Showing past storms only."
    age = live_age_min(pack)
    if age > STALE_MIN:
        return pack, f"The live feed stopped {fmt_age(age)} ago. What you see is NOT current."
    return pack, f"Live. Updated {fmt_age(age)} ago."


def live_age_min(pack: Pack) -> float:
    last = pack.t0(len(pack) - 1).astype("datetime64[s]").astype(dt.datetime)
    return (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - last).total_seconds() / 60


def fmt_age(minutes: float) -> str:
    return f"{minutes:.0f} min" if minutes < 120 else f"{minutes / 60:.0f} h" if minutes < 2880 else f"{minutes / 1440:.0f} days"


def fmt_time(t) -> str:
    """UTC and Arizona local time (Mountain Standard Time all year, UTC-7; New Mexico is one hour ahead in summer)."""
    d = np.datetime64(t, "s").astype(dt.datetime)
    return f"{d:%d %b %Y, %H:%M} UTC ({d - dt.timedelta(hours=7):%I:%M %p} Arizona time)"


def replay_packs() -> list[Path]:
    return list_packs(PACKS) if PACKS.exists() else []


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


def headline(a: dict | None) -> tuple[str, str, str]:
    """(level, title, colour) for a road segment's alert; None = nothing expected."""
    if a is None:
        return "clear", "No dust expected in the next hour", GREEN
    if a.get("tier") == "new_storm":
        return "possible", f"Dust possible {when(a)}", AMBER
    return "nearby", f"Dust {when(a)}", RED


def advice(level: str) -> str:
    return {"nearby": "Slow down early. If visibility drops, pull completely off the road, turn off all lights, keep your "
                      "seat belt on and your foot off the brake, and wait for it to pass.",
            "possible": "No station reports dust yet. Stay alert, check the official warning, and be ready to slow down and pull off.",
            "clear": "Conditions can change quickly in the desert. Check again before long stretches."}[level]


def draw_map(pack: Pack, k: int, layer: str, lead_index: int = 1, highlight: list[int] | None = None, size=(6.2, 3.3),
             truth: bool = False):
    """One map panel. layer: 'prob' | 'rgb' | 'gate'. Interstate 10 in white, the chosen stretch thick, stations that
    report dust now in red. truth=True rings the stations that reported dust at that lead (replay only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=size, facecolor=BG)
    ext = pack.extent
    if layer == "rgb":
        ax.imshow(pack.rgb(k), origin="lower", extent=ext, aspect="auto")
    elif layer == "gate":
        ax.imshow(pack.gate(k), origin="lower", extent=ext, vmin=0, vmax=1, cmap="YlOrBr", aspect="auto")
    else:
        ax.imshow(pack.probs(k)[lead_index], origin="lower", extent=ext, vmin=0, vmax=1, cmap="magma", aspect="auto")
    road = np.asarray(pack.meta["road"], float)
    ax.plot(road[:, 0], road[:, 1], color="white", lw=1.3, alpha=0.85)
    for n in highlight or []:
        ax.plot(road[n:n + 2, 0], road[n:n + 2, 1], color="#7FD4FF", lw=3.2, solid_capstyle="round")
    xy, now, y = pack.stations(k)
    if len(xy):
        ax.scatter(xy[now == -1, 0], xy[now == -1, 1], s=5, c="#CFC8BD", alpha=0.55, zorder=4)
        ax.scatter(xy[now == 1, 0], xy[now == 1, 1], s=22, c=RED, edgecolors="white", lw=0.6, zorder=6)
        if truth and y.shape[1] > lead_index:
            hit = y[:, lead_index] == 1
            ax.scatter(xy[hit, 0], xy[hit, 1], s=70, facecolors="none", edgecolors="#7CFFB2", lw=1.3, zorder=5)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_axis_off()
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig


def css(extra: str = "") -> None:
    st.markdown(f"""<style>
    .block-container {{padding-top: 4.2rem; padding-bottom: 3rem;}}
    #MainMenu, footer {{visibility: hidden;}}
    .da-chip {{display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; letter-spacing:0.04em;
               text-transform:uppercase; border:1px solid {MUTED}; color:{MUTED};}}
    .da-chip.live {{border-color:{GREEN}; color:{GREEN};}} .da-chip.stale {{border-color:{RED}; color:{RED};}}
    .da-card {{border-radius:14px; padding:20px 22px; margin:10px 0 14px 0; border:1px solid rgba(255,255,255,0.08);}}
    .da-card h2 {{margin:0 0 4px 0; padding:0; font-size:1.7rem; line-height:1.2;}}
    .da-card p {{margin:6px 0 0 0; font-size:1.02rem; line-height:1.45;}}
    .da-card .sub {{color:{MUTED}; font-size:0.9rem;}}
    .da-strip {{display:flex; gap:2px; margin:6px 0 2px 0;}}
    .da-strip div {{flex:1; height:16px; border-radius:3px; background:#3A332D;}}
    .da-strip div.mine {{outline:2px solid #7FD4FF; outline-offset:1px;}}
    .da-ends {{display:flex; justify-content:space-between; color:{MUTED}; font-size:0.8rem;}}
    .da-brand {{color:{MUTED}; font-size:0.9rem; margin-left:8px;}}
    .da-foot {{color:{MUTED}; font-size:0.82rem; line-height:1.4; margin-top:26px;}}
    {extra}</style>""", unsafe_allow_html=True)


def strip_html(states: list[dict], mine: list[int]) -> str:
    """The whole of Interstate 10 as a row of coloured blocks, west to east."""
    cells = []
    for n, s in enumerate(states):
        col = headline(s["alert"])[2] if s["alert"] else "#3A332D"
        cells.append(f'<div class="{"mine" if n in mine else ""}" style="background:{col}" title="{s["segment"]}"></div>')
    return f'<div class="da-strip">{"".join(cells)}</div><div class="da-ends"><span>&larr; West: California line</span><span>East: El Paso &rarr;</span></div>'
