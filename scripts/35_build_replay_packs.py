"""Step 35: replay packs for the two apps (apps/analyst.py, apps/driver.py).

    python -u scripts/35_build_replay_packs.py [--top 5] [--events dust_20250825_2236 ...] [--out app_data]

Runs the product model (product.checkpoints, the tier policy and the alert hysteresis exactly as in app/predict.py)
over every stored forecast time of a few 2025 validation storms and writes one pack per storm (app/pack.py): the
probability maps, the ground gate, the satellite Dust RGB (red-green-blue composite), the Interstate 10 alerts as a
driver would have seen them, and what the airport stations reported afterwards. The apps then need no model and no
raw data. Storms: --events, plus the --top storms of the validation half with the most station dust reports.
Each pack says whether the storm was HELD OUT from the training of the model shown (2025 events are split in two
halves by hash; only one half is out of sample for a given checkpoint). The 2026 test year is never used.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NAMES = {"dust_20250825_2236": "Phoenix haboob, 25 August 2025"}


def main():
    from dustahead import load_config
    from dustahead.app.pack import PackWriter
    from dustahead.app.predict import AlertTracker, DustAhead
    from dustahead.data.sampler import load_sample, paint_station_now
    from dustahead.train.dataset import _event_hash

    ap = argparse.ArgumentParser()
    ap.add_argument("--events", nargs="*", default=list(NAMES))
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--out", default="app_data")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    root = Path(cfg["paths"]["samples"])
    idx = pd.read_csv(root / "index.csv")
    val = idx[(idx.split == "val") & (idx.kind == "dust")]
    frac = cfg["splits"].get("val_from_2025") or 0.0
    fold = cfg["splits"].get("val_fold", 0)
    held = val.event.map(lambda e: (_event_hash(e) < frac) if str(fold) == "0" else (_event_hash(e) >= frac))
    rank = val[held].groupby("event")[["pos15", "pos30", "pos60"]].sum().sum(1).sort_values(ascending=False)
    events = [e for e in a.events if e in set(val.event)] + [e for e in rank.index[: a.top] if e not in a.events]
    missing = [e for e in a.events if e not in set(val.event)]
    if missing:
        print("not in the validation samples, skipped:", missing, flush=True)
    E = DustAhead(cfg["product"]["checkpoints"], cfg)
    print("model:", E.member_names, "| storms:", events, flush=True)
    for ev in events:
        files = sorted((root / "val").glob(f"{ev}_*.npz"))
        out_of_sample = bool(held[val.event == ev].iloc[0])
        t = pd.Timestamp(ev.split("_", 1)[1].replace("_", " "))
        title = NAMES.get(ev, f"Dust storm, {t:%d %B %Y}".lstrip("0"))
        note = ("Held out: the model shown never trained on this storm." if out_of_sample
                else "In-sample: this storm was in the training half of 2025 for the model shown, so its forecast flatters the model.")
        W = PackWriter(E, ev, "replay", title, AlertTracker(cfg), note)
        n_alert = 0
        for f in files:
            s = load_sample(f)
            ij, now = s["st_ij"], s["st_now"]
            out = E.predict_array(s["x"].astype(np.float32), paint_station_now(ij, now, s["x"].shape[1:])[None], ij, now,
                                  xf=s.get("xf"), xr=s.get("xr"))
            asos = (s["st_src"] == 0) if "st_src" in s else np.ones(len(ij), bool)      # airport stations only
            n_alert += len(W.add(out, s["t0"], ij[asos], now[asos], s["st_y"][asos], rgb=s["dust_rgb"]))
        p = W.save(Path(a.out) / f"{ev}.npz")
        print(f"{ev}: {len(files)} forecasts, {n_alert} segment-alerts shown, {'held out' if out_of_sample else 'IN-SAMPLE'}, "
              f"{p.stat().st_size / 1e6:.1f} MB -> {p}", flush=True)


if __name__ == "__main__":
    main()
