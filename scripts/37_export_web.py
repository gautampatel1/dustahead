"""Step 37: export forecast packs to the static web applications in docs/ (board and driver).

    python scripts/37_export_web.py [--packs app_data] [--out docs/data]
    python scripts/37_export_web.py --live app_data/live.npz      # the live feed only (called by the live worker)

The two web applications are plain HTML and JavaScript, so they can be served from any static host (for example
GitHub Pages) with no server and no Python. This step turns each pack (dustahead/app/pack.py) into files a browser
reads directly:
  docs/data/catalog.json            the list of storms, the road, the alert rules, and every alert EPISODE with its outcome
  docs/data/<storm>/meta.json       forecast times, alerts as shown, chance along the road, station reports
  docs/data/<storm>/p_<k>.png       chance of dust: red, green, blue channel = 15, 30, 60 minutes ahead (0-255), north up
  docs/data/<storm>/s_<k>.jpg       satellite Dust RGB (red-green-blue composite) at forecast time
  docs/data/<storm>/g_<k>.png       ground gate, grey (0-255)
An alert episode is one unbroken run of alerts on one road segment. Outcome, judged with the airport stations
within 50 km of the segment from the start of the episode to one hour after its end:
  hit           a station reported dust
  false_alarm   stations reported, none reported dust
  unverifiable  no station within 50 km reported at all
A miss is dust reported near a segment with no alert on it in the hour before.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dustahead.app.pack import Pack, list_packs  # noqa: E402

HOUR = 6          # forecasts per hour


def near_dust(p: Pack, radius_km: float = 50.0):
    """(T, n_seg) arrays: any station within radius reports dust at t0 / any station within radius reports at all."""
    road = np.asarray(p.meta["road"], float)
    mid = (road[:-1] + road[1:]) / 2
    T, n = len(p), len(p.segments)
    dust, seen = np.zeros((T, n), bool), np.zeros((T, n), bool)
    for t in range(T):
        xy, now, _ = p.stations(t)
        if not len(xy):
            continue
        d = np.hypot((xy[:, None, 0] - mid[None, :, 0]) * 93.0, (xy[:, None, 1] - mid[None, :, 1]) * 111.0) <= radius_km
        dust[t] = (d & (now == 1)[:, None]).any(0)
        seen[t] = (d & (now != 0)[:, None]).any(0)
    return dust, seen


def episodes(p: Pack):
    dust, seen = near_dust(p)
    T, n = dust.shape
    on = np.zeros((T, n), bool)
    info = {}
    for t in range(T):
        for a in p.alerts(t):
            s = p.segments.index(a["segment"])
            on[t, s] = True
            info[(t, s)] = a
    eps, misses = [], []
    for s in range(n):
        t = 0
        while t < T:
            if on[t, s]:
                e = t
                while e + 1 < T and on[e + 1, s]:
                    e += 1
                w = slice(t, min(T, e + HOUR + 1))
                first = next((q for q in range(w.start, w.stop) if dust[q, s]), None)
                already = bool(dust[max(0, t - 1):t + 1, s].any())
                outcome = "hit" if first is not None else "false_alarm" if seen[w, s].any() else "unverifiable"
                peak = max(info[(q, s)]["p_max"] for q in range(t, e + 1))
                eps.append(dict(seg=s, start=t, end=e, tier=info[(t, s)].get("tier", "nearby"), peak=round(float(peak), 3), outcome=outcome,
                                first_dust=first, lead_min=None if first is None or already else int((first - t) * 10)))
                t = e
            t += 1
        for t in range(T):                      # dust begins near the segment with no alert on it in the hour before
            if dust[t, s] and not dust[max(0, t - HOUR):t, s].any() and not on[max(0, t - HOUR):t + 1, s].any():
                misses.append(dict(seg=s, k=t, peak=round(float(p.a["road_p"][max(0, t - HOUR):t + 1, :, s].max()) / 255, 3)))
    return eps, misses


def export(pack_path: Path, out: Path) -> dict:
    p = Pack(pack_path)
    d = out / p.meta["name"]
    d.mkdir(parents=True, exist_ok=True)
    T = len(p)
    for k in range(T):
        pr = p.a["probs"][k]                                                   # (L, ny, nx) uint8, row 0 = south
        Image.fromarray(np.dstack([pr[0], pr[min(1, len(pr) - 1)], pr[-1]])[::-1]).save(d / f"p_{k}.png", optimize=True)
        Image.fromarray(p.rgb(k)[::-1]).save(d / f"s_{k}.jpg", quality=82)
        Image.fromarray(p.a["gate"][k][::-1]).save(d / f"g_{k}.png", optimize=True)
    eps, misses = episodes(p)
    stations = []
    for k in range(T):
        xy, now, y = p.stations(k)
        stations.append([[round(float(a), 3), round(float(b), 3), int(c)] + [int(v) for v in yy] for (a, b), c, yy in zip(xy, now, y) if c != 0 or (yy >= 0).any()])
    meta = dict(id=p.meta["name"], title=p.meta["title"], note=p.meta["note"], models=p.meta["models"],
                t0=[str(p.t0(k)) + "Z" for k in range(T)], alerts=[p.alerts(k) for k in range(T)],
                road_p=(p.a["road_p"].astype(int) * 100 // 255).tolist(), stations=stations, episodes=eps, misses=misses)
    (d / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    count = lambda o: sum(e["outcome"] == o for e in eps)   # noqa: E731
    leads = [e["lead_min"] for e in eps if e["lead_min"] is not None and e["lead_min"] > 0]
    kind = "quiet" if p.meta["name"].startswith("nodust") else "dust"
    return dict(id=p.meta["name"], title=p.meta["title"], kind=kind, note=p.meta["note"], held_out=p.meta["note"].startswith("Held out"),
                start=str(p.t0(0)) + "Z", end=str(p.t0(T - 1)) + "Z", n=T, peak_k=int(np.argmax([len(a) for a in meta["alerts"]])),
                hits=count("hit"), false_alarms=count("false_alarm"), unverifiable=count("unverifiable"), misses=len(misses),
                median_lead_min=(int(np.median(leads)) if leads else None), max_chance=int(p.a["road_p"].max()) * 100 // 255)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs", default="app_data")
    ap.add_argument("--out", default="docs/data")
    ap.add_argument("--live", default=None, help="export only this live pack (app_data/live.npz) to <out>/live; the catalog is left alone")
    a = ap.parse_args()
    out = Path(a.out)
    if a.live:
        s = export(Path(a.live), out)
        print(f"live feed: {s['n']} forecasts to {s['end']} -> {out / 'live'}")
        return
    packs = list_packs(a.packs)
    if not packs:
        sys.exit(f"no packs in {a.packs}: run scripts/35_build_replay_packs.py first")
    storms = [export(f, out) for f in packs]
    m = Pack(packs[0]).meta
    cat = dict(generated=str(np.datetime64("now")) + "Z", storms=sorted(storms, key=lambda s: s["start"], reverse=True), leads=m["leads"],
               grid=m["grid"], segments=m["segments"], towns=m["towns"], road=m["road"], tiers=m["tiers"], step_min=m["step_min"],
               min_hold_steps=m["min_hold_steps"], models=m["models"])
    (out / "catalog.json").write_text(json.dumps(cat, separators=(",", ":")))
    for s in storms:
        print(f"{s['id']}: {s['n']} forecasts | episodes: {s['hits']} hit, {s['false_alarms']} false alarm, {s['unverifiable']} unverifiable | "
              f"{s['misses']} missed | median lead {s['median_lead_min']} min")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"{len(storms)} storms -> {out} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
