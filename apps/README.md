# The two DustAhead apps

| App | For | Run |
|---|---|---|
| `apps/driver.py` | A driver or passenger: is dust expected on my stretch of Interstate 10 in the next hour? | `streamlit run apps/driver.py` |
| `apps/analyst.py` | An analyst: what the model saw, forecast and told drivers, and what happened. | `streamlit run apps/analyst.py` |

Both read **forecast packs** only (`dustahead/app/pack.py`), so they need `apps/requirements.txt` (Streamlit, numpy,
matplotlib) and no model, no torch and no raw data.

- **Replay packs** of past storms: `python scripts/35_build_replay_packs.py` on the machine that has the samples and
  the checkpoint; writes `app_data/<event>.npz`. Each pack says whether the storm was held out from training.
- **Live feed**: `python scripts/36_live_worker.py` on the same machine keeps `app_data/live.npz` fresh every
  10 minutes. A public copy of the apps reads it from the web address in the environment variable
  `DUSTAHEAD_LIVE_URL`. A feed older than 40 minutes is shown as stale, never as current.
- **Alerts on the phone**: `36_live_worker.py --push` sends one ntfy (https://ntfy.sh) notification when an alert
  switches on for a road segment, to the topic `dustahead-i10-<segment number>`. In the page itself the driver's
  stretch refreshes every minute and shows a banner with a tone when it gets worse.

The reliability figures the apps quote ("about 4 in 5", "about 1 in 7") are the measured ones in
`configs/default.yaml` (`product.tiers`), valid for the model named there. A research prototype: not an official
warning, and it says so on every page.
