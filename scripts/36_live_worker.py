"""Step 36: the live worker. Runs the model on current data every 10 minutes and keeps the live feed fresh.

    python -u scripts/36_live_worker.py [--once] [--hours 6] [--out app_data/live.npz] [--push]

Each cycle: DustAhead.predict() on the newest GOES (Geostationary Operational Environmental Satellite) scan, HRRR
(High-Resolution Rapid Refresh) fields and ASOS (Automated Surface Observing System) reports -> alert hysteresis ->
append to the live pack (the last --hours hours) -> write it atomically. The apps read that file; a public copy of
the apps reads it from product.live_feed_url, so it must be uploaded there by whatever sync the host uses.
--push sends a phone notification through ntfy (https://ntfy.sh, an open push service: no account, topics are public
by name) the FIRST time an alert switches on for a road segment, to the topic <product.push.topic_prefix>-<segment
number>. Nothing is sent without --push. A cycle that fails (no satellite file yet, network) is logged and skipped;
the feed then goes stale and the apps say so.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dustahead.keep_awake import keep_awake  # noqa: E402


def push_text(a: dict) -> tuple[str, str]:
    """(title, body) of the notification for one alert, in the same words as the driver app."""
    when = "now" if a["lead_min"] <= 15 else f"in about {a['lead_min']} min"
    if a.get("tier") == "new_storm":
        hr = a.get("hit_rate")
        return (f"Dust possible {when}: {a['segment']}",
                "No station reports dust yet." + (f" About 1 in {round(1 / hr)} alerts like this is followed by dust within an hour." if hr else "")
                + " Check the official warning. Research prototype.")
    return (f"Dust {when}: {a['segment']}", "Dust is already reported nearby. Be ready to pull aside. Research prototype, not an official warning.")


def ntfy(topic: str, title: str, body: str, server: str = "https://ntfy.sh") -> None:
    req = urllib.request.Request(f"{server}/{topic}", data=body.encode(), method="POST",
                                 headers={"Title": title.encode("ascii", "replace").decode(), "Tags": "warning", "Priority": "high"})
    urllib.request.urlopen(req, timeout=20).read()


def main():
    from dustahead import load_config
    from dustahead.app.pack import PackWriter
    from dustahead.app.predict import AlertTracker, DustAhead

    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--out", default="app_data/live.npz")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--web", default="docs/data", help="also export the feed for the web applications (scripts/37 --live); '' to skip")
    ap.add_argument("--publish", action="store_true", help="after each forecast, copy the web feed to the branch `live` of the "
                    "GitHub repository so the public site shows it (scripts/38_publish_live.py; needs .secrets/github_token.txt)")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    keep_awake(True)
    cfg = load_config(a.config)
    step = int(cfg["time"]["step_min"])
    E = DustAhead(cfg["product"]["checkpoints"], cfg)
    W = PackWriter(E, "live", "live", "Live", AlertTracker(cfg), "Live forecast on current data. Experimental.",
                   keep_last=int(a.hours * 60 / step))
    prefix = (cfg.get("product", {}).get("push", {}) or {}).get("topic_prefix", "dustahead-i10")
    active: set[str] = set()
    stop = Path(a.out).with_suffix(".stop")              # create this file to end the worker cleanly
    while not stop.exists():
        try:
            out, err = None, None
            for lag in (6, 20, 40, 70):            # newest first; step back when an input for that time has not landed yet
                try:
                    out = E.predict(dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=lag))
                    break
                except Exception as e:  # noqa: BLE001
                    err = e
                    print(f"  no forecast for now-{lag} min: {type(e).__name__}: {str(e)[:160]}", flush=True)
            if out is None:
                raise err
            if W.steps and W.steps[-1]["t0"] >= np.datetime64(out["t0"].replace(tzinfo=None), "s"):
                print(f"[{dt.datetime.now():%H:%M}] nothing newer than {out['t0']:%H:%M} UTC yet", flush=True)
                raise StopIteration
            shown = W.add(out, out["t0"].replace(tzinfo=None), out.get("station_ij"), out.get("station_now"))
            W.save(a.out)
            if a.web:           # the web applications read docs/data/live in Now mode
                subprocess.run([sys.executable, str(Path(__file__).with_name("37_export_web.py")), "--live", a.out, "--out", a.web], check=False)
                if a.publish:
                    subprocess.run([sys.executable, str(Path(__file__).with_name("38_publish_live.py")), "--folder", str(Path(a.web) / "live")], check=False)
            new = [x for x in shown if x["segment"] not in active]
            active = {x["segment"] for x in shown}
            print(f"[{dt.datetime.now():%H:%M}] t0 {out['t0']:%Y-%m-%d %H:%M} UTC: {len(shown)} alerts, {len(new)} new; "
                  f"weather-model analysis of {getattr(E, 'last_hrrr_time', None):%H:%M} UTC"
                  + (f"; {len(E.last_gaps)} satellite frame(s) filled from a neighbour" if getattr(E, "last_gaps", None) else ""), flush=True)
            if a.push:
                for x in new:
                    try:
                        ntfy(f"{prefix}-{W.meta()['segments'].index(x['segment']) + 1:02d}", *push_text(x))
                    except Exception as e:  # noqa: BLE001
                        print(f"  push failed: {type(e).__name__}: {e}", flush=True)
        except StopIteration:
            pass
        except Exception as e:  # noqa: BLE001
            print(f"[{dt.datetime.now():%H:%M}] cycle failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
        if a.once:
            break
        time.sleep(max(30.0, step * 60 - (time.time() % (step * 60))))


if __name__ == "__main__":
    main()
