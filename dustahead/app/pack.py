"""Forecast packs: everything the two apps show, with the model and the raw data left behind.

A pack is one compressed .npz holding a run of consecutive forecasts (10-minute steps) for one storm, or the most
recent hours of the live feed. The apps (apps/analyst.py, apps/driver.py) read ONLY packs, so they need numpy and
matplotlib but no torch, no satellite readers and no training data. That is what lets them run on a small public
web host while the model keeps running where the data and the GPU (graphics processing unit) are.

Arrays, T forecasts x L leads on the ny x nx grid (row 0 = south):
  t0        (T,)  datetime64[s]   forecast time, UTC (Coordinated Universal Time)
  probs     (T, L, ny, nx) uint8  P(dust) x 255
  gate      (T, ny, nx) uint8     ground gate sigmoid(h) x 255: can the surface emit dust?
  rgb       (T, ny, nx, 3) uint8  satellite Dust RGB (red-green-blue composite) at t0
  road_p    (T, L, n_seg) uint8   max P(dust) x 255 along each Interstate 10 segment
  road_gen  (T, n_seg) bool       True = no station within 50 km reports dust at t0 ("new storm" tier)
  st_ij     (T, S, 2) int16       station grid cells, padded with -1
  st_now    (T, S) int8           report at t0: 1 dust, -1 clear report, 0 none; padded with 0
  st_y      (T, S, L) int8        what the station reported at t0 + lead: 1 dust, 0 no dust, -1 unknown (replay only)
  alerts    (T,)  str             JSON list of the alerts SHOWN at this forecast (after hysteresis)
  meta      ()    str             JSON: name, kind (replay | live), leads, grid, model, segments, road, tiers, note
The hit rates in meta["tiers"] are the measured ones from configs/default.yaml (product.tiers); they are attached to
alerts only when the pack was made with the model they were measured for.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VERSION = 1


def _u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(a, np.float32) * 255.0), 0, 255).astype(np.uint8)


class PackWriter:
    """Collects forecasts one at a time and writes a pack. `engine` is a predict.DustAhead (duck-typed: it must offer
    road_cells(), leads, grid, cfg, member_names), `tracker` an optional predict.AlertTracker for hysteresis."""

    def __init__(self, engine, name: str, kind: str = "replay", title: str | None = None, tracker=None, note: str = "",
                 keep_last: int | None = None):
        self.e, self.name, self.kind, self.title, self.tracker, self.note = engine, name, kind, title or name, tracker, note
        self.keep_last = keep_last
        self.segs = engine.road_cells()
        self.steps: list[dict] = []

    def add(self, out: dict, t0, st_ij=None, st_now=None, st_y=None, rgb=None) -> list[dict]:
        """out: the dict from DustAhead.predict_array / predict. Returns the alerts shown for this step."""
        probs = np.asarray(out["probs"], np.float32)
        alerts = out["alerts"]
        if self.tracker is not None:
            alerts = self.tracker.update(alerts, probs, self.e)
        gen = out.get("genesis")
        L, n = probs.shape[0], len(self.segs)
        road_p = np.zeros((L, n), np.float32)
        road_gen = np.ones(n, bool)
        for k, (_, i, j) in enumerate(self.segs):
            road_p[:, k] = probs[:, i, j].max(1)
            if gen is not None:
                road_gen[k] = bool(gen[i, j].all())
        if rgb is None:
            rgb = out.get("dust_rgb")
        rgb = np.zeros(probs.shape[1:] + (3,), np.uint8) if rgb is None else np.asarray(rgb)
        if rgb.dtype != np.uint8:
            rgb = _u8(rgb)
        S = 0 if st_ij is None else len(st_ij)
        self.steps.append(dict(
            t0=np.datetime64(str(t0)[:19].replace(" ", "T"), "s"), probs=_u8(probs), gate=_u8(out["gate"]), rgb=rgb,
            road_p=_u8(road_p), road_gen=road_gen,
            st_ij=np.zeros((0, 2), np.int16) if S == 0 else np.asarray(st_ij, np.int16),
            st_now=np.zeros(0, np.int8) if st_now is None else np.asarray(st_now, np.int8),
            st_y=np.full((S, L), -1, np.int8) if st_y is None else np.asarray(st_y, np.int8),
            alerts=json.dumps([{k: (None if v is None else (v if isinstance(v, (str, bool)) else float(v) if isinstance(v, float) else int(v) if isinstance(v, (int, np.integer)) else float(v)))
                                for k, v in a.items()} for a in alerts])))
        if self.keep_last and len(self.steps) > self.keep_last:
            self.steps = self.steps[-self.keep_last:]
        return alerts

    def meta(self) -> dict:
        e = self.e
        P = e.cfg.get("product", {})
        T = P.get("tiers") or {}
        from .predict import I10, I10_NAMES     # late import: the constants live with the engine
        g = e.grid
        return dict(version=VERSION, name=self.name, title=self.title, kind=self.kind, note=self.note,
                    leads=list(e.leads), models=list(e.member_names),
                    grid=dict(lon_min=g.lon_min, lon_max=g.lon_max, lat_min=g.lat_min, lat_max=g.lat_max, ny=g.shape[0], nx=g.shape[1]),
                    segments=[s[0] for s in self.segs], road=[list(p) for p in I10], towns=list(I10_NAMES),
                    tiers={k: dict(thresholds=list(T[k]["thresholds"]), hit_rate=float(T[k]["hit_rate"]),
                                   coverage=float(T[k].get("coverage", float("nan")))) for k in ("nearby", "new_storm") if k in T},
                    step_min=int(e.cfg["time"]["step_min"]), min_hold_steps=int(P.get("min_hold_steps", 3)))

    def save(self, path: str | Path) -> Path:
        if not self.steps:
            raise ValueError("no forecasts to write")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        S = max(len(s["st_ij"]) for s in self.steps)
        L = self.steps[0]["probs"].shape[0]

        def pad(a, shape, fill):
            o = np.full(shape, fill, a.dtype)
            o[: len(a)] = a
            return o
        arrays = dict(
            t0=np.array([s["t0"] for s in self.steps]), probs=np.stack([s["probs"] for s in self.steps]),
            gate=np.stack([s["gate"] for s in self.steps]), rgb=np.stack([s["rgb"] for s in self.steps]),
            road_p=np.stack([s["road_p"] for s in self.steps]), road_gen=np.stack([s["road_gen"] for s in self.steps]),
            st_ij=np.stack([pad(s["st_ij"], (S, 2), -1) for s in self.steps]),
            st_now=np.stack([pad(s["st_now"], (S,), 0) for s in self.steps]),
            st_y=np.stack([pad(s["st_y"], (S, L), -1) for s in self.steps]),
            alerts=np.array([s["alerts"] for s in self.steps]), meta=np.array(json.dumps(self.meta())))
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)                       # atomic: a reader never sees a half-written feed
        return path


class Pack:
    """A loaded pack. Small accessors so the apps never touch the raw encoding."""

    def __init__(self, source):
        with np.load(source, allow_pickle=False) as z:
            self.a = {k: z[k] for k in z.files}
        self.meta = json.loads(str(self.a["meta"]))
        self.leads = self.meta["leads"]
        self.segments = self.meta["segments"]
        g = self.meta["grid"]
        self.extent = [g["lon_min"], g["lon_max"], g["lat_min"], g["lat_max"]]
        self.shape = (g["ny"], g["nx"])

    def __len__(self) -> int:
        return len(self.a["t0"])

    def t0(self, k: int) -> np.datetime64:
        return self.a["t0"][k]

    def probs(self, k: int) -> np.ndarray:
        return self.a["probs"][k].astype(np.float32) / 255.0

    def gate(self, k: int) -> np.ndarray:
        return self.a["gate"][k].astype(np.float32) / 255.0

    def rgb(self, k: int) -> np.ndarray:
        return self.a["rgb"][k]

    def road_p(self, k: int) -> np.ndarray:
        return self.a["road_p"][k].astype(np.float32) / 255.0

    def alerts(self, k: int) -> list[dict]:
        return json.loads(str(self.a["alerts"][k]))

    def stations(self, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(lon, lat) arrays, report at t0, reports at the leads, for the real (unpadded) stations of step k."""
        ij = self.a["st_ij"][k]
        ok = ij[:, 0] >= 0
        ij = ij[ok]
        lon0, lon1, lat0, lat1 = self.extent
        ny, nx = self.shape
        lon = lon0 + (ij[:, 1] + 0.5) * (lon1 - lon0) / nx
        lat = lat0 + (ij[:, 0] + 0.5) * (lat1 - lat0) / ny
        return np.stack([lon, lat], 1), self.a["st_now"][k][ok], self.a["st_y"][k][ok]

    def segment_state(self, k: int) -> list[dict]:
        """One row per Interstate 10 segment, west to east: its alert (or None), and max P per lead."""
        by_seg = {a["segment"]: a for a in self.alerts(k)}
        rp = self.road_p(k)
        return [dict(segment=s, alert=by_seg.get(s), p=[float(v) for v in rp[:, n]], new_storm=bool(self.a["road_gen"][k][n]))
                for n, s in enumerate(self.segments)]

    def verify(self, k: int, radius_km: float = 50.0) -> list[dict]:
        """Replay only. For each alert shown at step k: did a station within `radius_km` of that segment report dust
        at any lead (within the hour)? None when no station near the segment reported at all."""
        xy, _, y = self.stations(k)
        road = np.asarray(self.meta["road"], float)
        out = []
        for a in self.alerts(k):
            n = self.segments.index(a["segment"])
            mid = (road[n] + road[n + 1]) / 2
            d = np.hypot((xy[:, 0] - mid[0]) * 93.0, (xy[:, 1] - mid[1]) * 111.0) if len(xy) else np.zeros(0)   # km at 33 N
            near = y[d <= radius_km] if len(xy) else y[:0]
            known = (near >= 0).any() if len(near) else False
            out.append(dict(a, verified=(bool((near == 1).any()) if known else None)))
        return out


def list_packs(folder: str | Path) -> list[Path]:
    """Replay packs in a folder, newest storm first (the live feed, live.npz, is not listed)."""
    return sorted((p for p in Path(folder).glob("*.npz") if p.stem != "live" and ".tmp" not in p.name), reverse=True)
