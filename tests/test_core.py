import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dustahead import load_config
from dustahead.data import physics
from dustahead.data.sampler import N_CH, assemble, paint_targets
from dustahead.data.synthetic import synthetic_sample
from dustahead.events.stations import has_code, label_reports
from dustahead.events.warnings import build_event_list, point_in_rings
from dustahead.eval.metrics import ece, scores_from_counts, station_scores, fss_np
from dustahead.eval.bootstrap import holm
from dustahead.grid import Grid

CFG = load_config()


def test_grid_roundtrip_and_size():
    g = Grid.from_config(CFG)
    assert g.shape == (200, 250)
    ew, ns = g.cell_km()
    assert 3 < ew < 5 and 3 < ns < 4
    i, j = g.to_ij(-112.01, 33.43)            # Phoenix
    lon, lat = g.lons()[j], g.lats()[i]
    assert abs(lon + 112.01) < g.dlon and abs(lat - 33.43) < g.dlat
    assert g.disk_mask(-112.01, 33.43, 12).sum() > 20
    dens = g.bin_points([-112.0, -112.0, -120.0], [33.4, 33.4, 33.4])
    assert dens.sum() == 2


def test_physics_worked_example():
    # clay 10 %: w' = 1.84 %; soil moisture 5 % -> f_w = 1.91 (proposal section 5)
    f = physics.moisture_factor(5.0, 10.0)
    assert abs(f - 1.91) < 0.02
    assert physics.moisture_factor(0.5, 10.0) == 1.0           # drier than w' -> no increase
    e_dry = physics.erodibility_prior(8.0, 0.5, 10.0, 1.0)    # u* = 0.46 m/s vs dry threshold 0.25
    e_wet = physics.erodibility_prior(8.0, 20.0, 10.0, 1.0)   # wet: threshold rises to 0.78 m/s
    assert e_dry > 0.9 and e_wet < 0.1


def test_wx_codes():
    assert has_code("BLDU", CFG["label"]["dust_codes"])
    assert has_code("VCBLDU", CFG["label"]["dust_codes"])
    assert has_code("TSRA BLDU", CFG["label"]["rain_codes"])
    assert not has_code("HZ", CFG["label"]["rain_codes"])


def test_label_rule_requires_warning_and_no_rain():
    stations = pd.DataFrame(dict(sid=["PHX"], lon=[-112.01], lat=[33.43], county=["Maricopa"]))
    t = pd.Timestamp("2025-08-26T02:00Z")
    obs = pd.DataFrame(dict(station=["PHX"] * 4, valid=[t] * 4, vsby=[0.25, 0.25, 0.25, 5.0],
                            wxcodes=["BLDU", "TSRA BLDU", "BLDU", "BLDU"]))
    w = pd.DataFrame(dict(phenomena=["DS"], wfo=["PSR"], year=[2025], eventid=[12],
                          issue=[t - pd.Timedelta(hours=1)], expire=[t + pd.Timedelta(minutes=30)], locations=["Maricopa, Pinal [AZ]"]))
    out = label_reports(obs, w, stations, CFG)
    assert out.label.tolist() == [1, 1, 1, 0]         # "-TSRA +DS" is still dust (Phoenix 2025-08-26); visibility kills row 4
    assert out.rain_too.tolist() == [False, True, False, False]
    assert out.severe.tolist() == [1, 1, 1, 0]
    # rain-only low visibility is NOT dust (no dust code)
    obs_rain = obs.iloc[:1].assign(wxcodes="+TSRA", vsby=0.5)
    assert label_reports(obs_rain, w, stations, CFG).label.tolist() == [0]
    # Storm Events entry can confirm instead of a warning
    se = pd.DataFrame(dict(begin=[t - pd.Timedelta(hours=1)], end=[t + pd.Timedelta(hours=1)], cz_name=["MARICOPA"]))
    far = w.assign(issue=t + pd.Timedelta(hours=5), expire=t + pd.Timedelta(hours=6))
    assert label_reports(obs.iloc[:1], far, stations, CFG, storm_events=se).label.tolist() == [1]
    # no warning -> no label even with dust code
    out2 = label_reports(obs.iloc[:1], w.assign(issue=t + pd.Timedelta(hours=5), expire=t + pd.Timedelta(hours=6)), stations, CFG)
    assert out2.label.tolist() == [0]
    # polygon check
    ring = np.array([[-113, 33], [-111, 33], [-111, 34], [-113, 34], [-113, 33]], float)
    assert point_in_rings(-112.0, 33.5, [ring]) and not point_in_rings(-110.0, 33.5, [ring])


def test_event_clustering_and_null_days():
    t = pd.Timestamp("2025-08-25T22:00Z")
    rows = [dict(state="AZ", year=2025, wfo="PSR", eventid=k, phenomena="DS", significance="W",
                 issue=t + pd.Timedelta(minutes=40 * k), expire=t + pd.Timedelta(minutes=40 * k + 60), locations="Maricopa", area=1)
            for k in range(3)]
    rows.append(dict(state="AZ", year=2025, wfo="PSR", eventid=9, phenomena="DS", significance="W",
                     issue=t + pd.Timedelta(days=3), expire=t + pd.Timedelta(days=3, hours=1), locations="Pinal", area=1))
    rows.append(dict(state="AZ", year=2025, wfo="PSR", eventid=50, phenomena="SV", significance="W",
                     issue=t + pd.Timedelta(days=10), expire=t + pd.Timedelta(days=10, hours=1), locations="Pinal", area=1))
    rows.append(dict(state="AZ", year=2025, wfo="PSR", eventid=51, phenomena="SV", significance="W",
                     issue=t + pd.Timedelta(hours=2), expire=t + pd.Timedelta(hours=3), locations="Pinal", area=1))
    ev = build_event_list(pd.DataFrame(rows))
    assert (ev.kind == "dust").sum() == 2            # three warnings 40 min apart = one event, + one 3 days later
    assert ev[ev.kind == "dust"].iloc[0].n_warnings == 3
    assert (ev.kind == "nodust").sum() == 1            # SV on the dust day is not a null day


def test_sample_times_window():
    from dustahead.data.sampler import sample_times
    ev = pd.Series(dict(t_start=pd.Timestamp("2025-08-25T22:36Z"), t_end=pd.Timestamp("2025-08-26T01:45Z")))
    ts = sample_times(ev, CFG)
    assert ts[0] == pd.Timestamp("2025-08-25T19:30Z").to_pydatetime()     # 3 h before, floored to 10 min
    assert ts[-1] <= pd.Timestamp("2025-08-26T03:50Z").to_pydatetime()    # 2 h after, ceiled
    assert 40 <= len(ts) <= 72 and (ts[1] - ts[0]).total_seconds() == 600


def test_synthetic_sample_shapes():
    g = Grid(nx=80, ny=64)
    s = synthetic_sample(g, np.random.default_rng(0))
    assert s["x"].shape == (N_CH, 64, 80) and N_CH == 62
    assert s["y"].shape == (3, 64, 80) and s["y"].max() == 1
    assert np.isfinite(s["x"].astype(np.float32)).all()


def test_paint_targets():
    g = Grid(nx=80, ny=64)
    st = pd.DataFrame(dict(lon=[-112.0, -106.0], lat=[33.0, 33.0], y_15=[1, 0], y_30=[1, -1], y_60=[-1, 0]))
    y, w = paint_targets(g, st, (15, 30, 60), 30.0)
    assert y[0].sum() > 0 and w[0].sum() > y[0].sum()      # positive disk + negative disk
    assert w[1].sum() == y[1].sum()                         # only the positive station at +30
    assert y[2].sum() == 0 and w[2].sum() > 0


def test_metrics():
    s = scores_from_counts(8, 2, 2, 88)
    assert abs(s["pod"] - 0.8) < 1e-9 and abs(s["far"] - 0.2) < 1e-9 and abs(s["csi"] - 8 / 12) < 1e-9
    p = np.array([0.9, 0.8, 0.2, 0.1, 0.6]); y = np.array([1, 1, 0, 0, -1])
    r = station_scores(p, y, 0.5)
    assert r["csi"] == 1.0 and r["n"] == 4 and r["bss"] > 0
    assert 0 <= ece(p, y) <= 1
    a = np.zeros((20, 20)); a[5:10, 5:10] = 1
    assert fss_np(a, a) == 1.0 and fss_np(a, np.roll(a, 8, 0)) < 0.5
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}


def test_extended_label_rule():
    """Synoptic rows: RWIS visibility needs <= 1 mi, no measured rain and a warning; PM10 needs >= threshold and a warning."""
    import pandas as pd
    from dustahead import load_config
    from dustahead.events.synoptic import label_extended
    cfg = load_config()
    t = pd.Timestamp("2025-08-25T23:00Z")
    st = pd.DataFrame(dict(sid=["RW1", "PM1"], lon=[-111.5, -111.6], lat=[32.9, 33.0], county=["Pinal", "Pinal"], source=["rwis", "pm10"]))
    warn = pd.DataFrame(dict(phenomena=["DS"], issue=[t - pd.Timedelta(hours=1)], expire=[t + pd.Timedelta(hours=1)],
                             wfo=["PSR"], year=[2025], eventid=[1], locations=["Pinal; Maricopa"]))
    ts = pd.DataFrame([("RW1", t, "visibility", 0.5), ("RW1", t, "precip_accum_one_hour", 0.0),
                       ("RW1", t + pd.Timedelta(minutes=5), "visibility", 0.5), ("RW1", t + pd.Timedelta(minutes=5), "precip_accum_one_hour", 0.2),
                       ("RW1", t + pd.Timedelta(hours=3), "visibility", 0.2),          # outside the warning
                       ("PM1", t, "PM_10_concentration", 1500.0), ("PM1", t + pd.Timedelta(hours=1), "PM_10_concentration", 40.0)],
                      columns=["stid", "valid", "variable", "value"])
    lab = label_extended(ts, st, warn, cfg)
    r = lab.set_index(["station", "valid"])
    assert r.loc[("RW1", t), "label"] == 1 and r.loc[("RW1", t), "severe"] == 0
    assert r.loc[("RW1", t + pd.Timedelta(minutes=5)), "label"] == 0        # rain measured -> not dust
    assert r.loc[("RW1", t + pd.Timedelta(hours=3)), "label"] == 0          # no warning
    assert r.loc[("PM1", t), "label"] == 1 and r.loc[("PM1", t), "severe"] == 1 and r.loc[("PM1", t), "tol_min"] == 30
    assert r.loc[("PM1", t + pd.Timedelta(hours=1)), "label"] == 0


def test_train_sources_mask(tmp_path):
    """label.train_sources: discs and station rows of excluded sources leave the loss; evaluation data untouched."""
    import copy
    import numpy as np
    from dustahead import load_config
    from dustahead.data.sampler import load_sample, save_sample
    from dustahead.data.synthetic import make_synthetic_dataset
    from dustahead.grid import Grid
    from dustahead.train.dataset import DustDataset
    cfg = copy.deepcopy(load_config()); cfg["paths"]["samples"] = str(tmp_path / "s")
    make_synthetic_dataset(cfg["paths"]["samples"], Grid.from_config(cfg), n=4, small=True)
    f = sorted((tmp_path / "s" / "train").glob("*.npz"))[0]
    s = load_sample(f)
    n = len(s["st_ij"]); src = np.zeros(n, np.int8); src[0] = 1           # station 0 becomes a road-weather station
    s["st_src"] = src; s["st_y"][0] = 1
    i, j = s["st_ij"][0]; s["y"][:, i, j] = 1; s["w"][:, i, j] = 1.0
    save_sample(f, s)
    cfg["label"]["train_sources"] = ["asos"]
    ds = DustDataset(cfg["paths"]["samples"], "train", cfg=cfg)
    k = [p.name for p in ds.files].index(f.name)
    b = ds[k]
    assert b["st_y"][0].tolist() == [-1, -1, -1] and b["w"][0, i, j] == 0.0
    cfg["label"]["train_sources"] = ["asos", "rwis"]
    b2 = DustDataset(cfg["paths"]["samples"], "train", cfg=cfg)[k]
    assert b2["st_y"][0].tolist() == [1, 1, 1] and b2["w"][0, i, j] == 1.0


def test_radar_latency_blanks_newest_frames():
    import numpy as np
    from dustahead.data.sampler import N_CH_IN, N_FCST, N_RADAR, input_stack, radar_drop_newest
    ny, nx = 8, 10
    s = dict(x=np.zeros((62, ny, nx), np.float16), st_ij=np.zeros((0, 2), np.int16), st_now=np.zeros(0, np.int8),
             xr=np.ones((N_RADAR, ny, nx), np.float16))
    full = input_stack(s, None, False, True, 0)
    lag = input_stack(s, None, False, True, radar_drop_newest({"channels": {"radar_latency_frames": 1}}))
    r0 = N_CH_IN + N_FCST
    assert full.shape == lag.shape and full[r0:].min() == 1.0
    assert lag[r0:r0 + N_RADAR - 1].min() == 1.0 and lag[r0 + N_RADAR - 1].max() == 0.0


def test_val_fold_none_with_index(tmp_path):
    """With an index.csv (as on real data): val_fold none sends every 2025 sample to train and leaves val empty."""
    import copy
    import pandas as pd
    from dustahead import load_config
    from dustahead.data.synthetic import make_synthetic_dataset
    from dustahead.grid import Grid
    from dustahead.train.dataset import DustDataset
    cfg = copy.deepcopy(load_config()); cfg["paths"]["samples"] = str(tmp_path)
    make_synthetic_dataset(str(tmp_path), Grid.from_config(cfg), n=8, small=True)
    rows = [dict(split=sp, file=f.name, event=f"ev{k % 4}", pos15=1, pos30=0, pos60=0, pix_pos=1)
            for sp in ("train", "val") for k, f in enumerate(sorted((tmp_path / sp).glob("*.npz")))]
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    n_val_dir = sum(r["split"] == "val" for r in rows)
    cfg["splits"]["val_fold"] = "none"
    assert len(DustDataset(str(tmp_path), "val", cfg=cfg)) == 0
    assert len(DustDataset(str(tmp_path), "train", cfg=cfg)) == len(rows)
    cfg["splits"]["val_fold"] = 0
    if n_val_dir:
        assert len(DustDataset(str(tmp_path), "train", cfg=cfg)) < len(rows)


def test_station_wind_uses_only_reports_up_to_t0():
    """20_add_wind.station_wind: inputs come from reports at or before t0 (hard rule 3); targets are the highest
    peak wind within +-10 min of t0 + lead."""
    import importlib.util
    import numpy as np
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("add_wind", Path(__file__).resolve().parents[1] / "scripts" / "20_add_wind.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    MIN = 60 * 10 ** 9
    t0 = 1000 * MIN
    t = np.array([-40, -5, 5, 30, 62], np.int64) * MIN + t0           # a 45 kt gust arrives 5 min AFTER t0
    series = {"KAAA": (t, np.array([8, 12, 45, 38, 20], np.float32), np.array([100, 99, 85, 80, 80], np.float32))}
    now, tgt = mod.station_wind(series, ["KAAA"], t0, [15, 30, 60])
    assert now[0] == 12 and now[1] == 4 and now[2] == -1               # newest report <= t0, change vs the one 35 min older
    assert tgt[0] == 45 and tgt[1] == 38 and tgt[2] == 20
    now2, tgt2 = mod.station_wind(series, ["KZZZ"], t0, [15, 30, 60])
    assert np.isnan(now2).all() and np.isnan(tgt2).all()


def test_add_wind_reads_event_file_in_nanoseconds(tmp_path):
    """20_add_wind on a real-shaped event file: station ids stay strings ("0E0") and times are nanoseconds whatever
    unit pandas parses them in, so the stored sample gets finite wind."""
    import importlib.util
    import numpy as np
    import pandas as pd
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("add_wind2", Path(__file__).resolve().parents[1] / "scripts" / "20_add_wind.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    (tmp_path / "events").mkdir(); (tmp_path / "val").mkdir()
    t = pd.date_range("2025-02-12 21:00", periods=8, freq="20min", tz="UTC")
    pd.DataFrame(dict(station="0E0", valid=t.astype(str), sknt=[5, 8, 10, 12, 30, 28, 15, 9], gust=[np.nan] * 3 + [20, 41, 35, np.nan, np.nan],
                      tmpf=[70, 70, 69, 68, 60, 59, 59, 58])).to_csv(tmp_path / "events" / "dust_x_1.csv", index=False)
    f = tmp_path / "val" / "dust_x_1_20250212T2205.npz"
    np.savez(f, st_ij=np.array([[5, 7]], np.int16), st_src=np.zeros(1, np.int8), t0=np.datetime64("2025-02-12T22:05"))
    mod._G.update(cfg={"time": {"leads_min": [15, 30, 60]}}, labels=tmp_path, cell={(5, 7): ["0E0"]}, force=False, ev={})
    assert mod.add_one(f).startswith("ok 1 now")
    z = np.load(f)
    assert z["st_wnow"][0, 0] == 20 and z["st_wnow"][0, 1] == 10 and z["st_wy"][0].tolist() == [41.0, 35.0, 15.0]


def test_dust_tiers_from_event_file(tmp_path):
    """22_add_dust_tiers: dust-coded reports give their visibility, other reports 99, no report NaN; the state at t0
    uses only reports at or before t0."""
    import importlib.util
    import numpy as np
    import pandas as pd
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("add_tiers", Path(__file__).resolve().parents[1] / "scripts" / "22_add_dust_tiers.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    (tmp_path / "events").mkdir(); (tmp_path / "val").mkdir()
    t = pd.to_datetime(["2025-02-12 22:00", "2025-02-12 22:07", "2025-02-12 22:20", "2025-02-12 22:36"], utc=True)
    pd.DataFrame(dict(station="0E0", valid=t.astype(str), vsby=[10, 2.5, 0.5, 6], dust_code=[False, True, True, False])
                 ).to_csv(tmp_path / "events" / "dust_x_1.csv", index=False)
    f = tmp_path / "val" / "dust_x_1_20250212T2205.npz"
    np.savez(f, st_ij=np.array([[5, 7], [9, 9]], np.int16), st_src=np.zeros(2, np.int8), t0=np.datetime64("2025-02-12T22:05"))
    mod._G.update(cfg={"time": {"leads_min": [15, 30, 60]}}, labels=tmp_path, cell={(5, 7): ["0E0"]}, force=False, ev={})
    assert mod.add_one(f).startswith("ok 1 targets, 1 blowing dust")
    z = np.load(f)
    assert z["st_dvis_now"][0] == 99 and z["st_dvis"][0, 0] == 0.5 and z["st_dvis"][0, 1] == 99 and np.isnan(z["st_dvis"][0, 2])
    assert np.isnan(z["st_dvis"][1]).all() and np.isnan(z["st_dvis_now"][1])


def test_two_tier_road_alerts():
    """product.tiers: the tier comes from the observation (dust within 50 km or not), each tier has its own
    threshold, and the measured hit rate is attached only for the model it was measured on."""
    import copy
    import numpy as np
    from dustahead import load_config
    from dustahead.app.predict import DustAhead
    cfg = copy.deepcopy(load_config())
    E = DustAhead.__new__(DustAhead)
    E.cfg, E.leads = cfg, cfg["time"]["leads_min"]
    cells = [("A", np.array([5]), np.array([5])), ("B", np.array([20]), np.array([20])), ("C", np.array([30]), np.array([30]))]
    E.road_cells = lambda n_per_segment=12: cells
    probs = np.zeros((3, 40, 40), np.float32)
    probs[1, 5, 5] = 0.55        # A: dust nearby, 0.55 >= 0.50 -> alert
    probs[2, 20, 20] = 0.35      # B: new storm, 0.35 >= 0.30 -> alert
    probs[0, 30, 30] = 0.40      # C: dust nearby, 0.40 < 0.50 -> none
    gen = np.ones((40, 40), bool); gen[5, 5] = gen[30, 30] = False
    al = {a["segment"]: a for a in E.road_alerts(probs, genesis_map=gen)}
    assert set(al) == {"A", "B"} and al["A"]["tier"] == "nearby" and al["B"]["tier"] == "new_storm" and al["B"]["lead_min"] == 60
    cfg["product"]["checkpoints"] = ["runs/other/best.pt"]
    assert E.road_alerts(probs, genesis_map=gen)[0]["hit_rate"] is None      # another model: the measured rates are not shown
    cfg["product"]["checkpoints"] = ["runs/gated_unet_v8/best.pt"]
    al = {a["segment"]: a for a in E.road_alerts(probs, genesis_map=gen)}
    assert al["A"]["hit_rate"] == 0.78 and al["B"]["hit_rate"] == 0.14
    assert E.road_alerts(probs, 0.9, genesis_map=gen) == []  # an explicit threshold still overrides the tier policy


def test_station_confirmed_labels_only_raise_and_repaint():
    """The parallel label version adds positives (station rows, pixel discs, the current-report input) and never
    lowers or un-masks anything; without an entry the sample is returned untouched."""
    from dustahead.data.sampler import apply_confirmed
    s = dict(st_ij=np.array([[10, 10], [30, 30], [50, 50]]), st_y=np.array([[0, 0, 0], [1, 1, 0], [-1, 0, 0]], np.int8),
             st_now=np.array([0, 1, -1], np.int8), y=np.zeros((3, 64, 64), np.float32), w=np.zeros((3, 64, 64), np.float32),
             genesis=np.array(False))
    assert apply_confirmed(s, None) is s
    c = np.array([[0, 1, 1, 1], [0, 0, 0, 0], [1, 0, 0, 1]], np.int8)      # (S, L + 1): leads, then the report at t0
    o = apply_confirmed(s, c)
    assert o["st_y"].tolist() == [[0, 1, 1], [1, 1, 0], [-1, 0, 0]]        # strict 1 kept, -1 stays -1
    assert o["st_now"].tolist() == [1, 1, -1]
    assert o["y"][1, 10, 10] == 1 and o["w"][1, 10, 12] == 1 and o["y"][0].sum() == 0
    assert s["st_y"][0].tolist() == [0, 0, 0] and s["y"].sum() == 0        # the stored sample is not modified


def test_station_event_days_hidden_from_strict_runs(tmp_path):
    """Days found from station reports alone carry dust the strict rule labels 0, so only label.variant
    station_confirmed may see them."""
    import pandas as pd
    from dustahead.train.dataset import split_files
    (tmp_path / "train").mkdir()
    rows = []
    for ev in ("dust_20240101_0000", "stndust_20240202_0000"):
        f = f"{ev}_20240101T0000.npz"
        (tmp_path / "train" / f).write_bytes(b"")
        rows.append(dict(split="train", file=f, event=ev, pos15=0, pos30=0, pos60=0))
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    cfg = {"splits": {"val_from_2025": 0.5}}
    assert len(split_files(tmp_path, "train", cfg)[0]) == 1
    assert len(split_files(tmp_path, "train", {**cfg, "label": {"variant": "station_confirmed"}})[0]) == 2
    (tmp_path / "index.csv").unlink()
    assert len(split_files(tmp_path, "train", cfg)[0]) == 1


def _fake_engine():
    """A DustAhead engine without a checkpoint: enough for the road, tier and pack logic."""
    from dustahead import load_config
    from dustahead.app.predict import DustAhead
    from dustahead.grid import Grid
    E = DustAhead.__new__(DustAhead)
    E.cfg = load_config()
    E.grid = Grid.from_config(E.cfg)
    E.leads = E.cfg["time"]["leads_min"]
    E.member_names = ["gated_unet_v8"]
    return E


def synthetic_storm(E, n_steps=24, seed=0):
    """Forecast dicts for a made-up dust wall moving east along Interstate 10 (for app and pack tests only)."""
    from dustahead.app.predict import I10
    ny, nx = E.grid.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    rng = np.random.default_rng(seed)
    st_i, st_j = E.grid.to_ij(np.array([p[0] for p in I10[3:16]]), np.array([p[1] for p in I10[3:16]]) + 0.05)
    st_ij = np.stack([st_i, st_j], 1)
    for t in range(n_steps):
        ci, cj = E.grid.to_ij(np.array([-112.6 + 0.12 * t]), np.array([33.3 - 0.06 * t]))
        d = np.hypot(yy - ci[0], xx - cj[0])
        amp = np.clip((t - 3) / 5, 0, 1) * np.clip((n_steps - t) / 5, 0, 1)
        probs = np.stack([amp * np.exp(-(d / (9 + 4 * l)) ** 2) * (1 - 0.12 * l) for l in range(len(E.leads))]).astype(np.float32)
        near = np.hypot(st_ij[:, 0] - ci[0], st_ij[:, 1] - cj[0])
        now = np.where((near < 6) & (amp > 0.6), 1, -1).astype(np.int8)
        y = np.stack([((near < 7 + 2 * l) & (amp > 0.5)).astype(np.int8) for l in range(len(E.leads))], 1)
        gen = E.genesis_map(st_ij, now, (ny, nx))
        rgb = np.clip(rng.normal(0.35, 0.03, (ny, nx, 3)) + probs[0][..., None] * np.array([0.5, 0.0, 0.3]), 0, 1)
        yield dict(probs=probs, gate=np.clip(0.3 + 0.6 * (yy < ny * 0.6), 0, 1).astype(np.float32), genesis=gen,
                   alerts=E.road_alerts(probs, genesis_map=gen), dust_rgb=rgb), np.datetime64("2025-08-25T22:00") + np.timedelta64(10 * t, "m"), st_ij, now, y


def test_forecast_pack_round_trip(tmp_path):
    """A pack keeps the maps, the alerts as shown (with tiers and hold-over) and the later station reports."""
    from dustahead.app.pack import Pack, PackWriter, list_packs
    from dustahead.app.predict import AlertTracker
    E = _fake_engine()
    W = PackWriter(E, "dust_test", "replay", "Test storm", AlertTracker(E.cfg), "note")
    shown = [W.add(out, t0, ij, now, y) for out, t0, ij, now, y in synthetic_storm(E)]
    p = Pack(W.save(tmp_path / "dust_test.npz"))
    assert len(p) == 24 and p.leads == [15, 30, 60] and len(p.segments) == 24 and list_packs(tmp_path) == [tmp_path / "dust_test.npz"]
    k = max(range(24), key=lambda t: len(shown[t]))
    assert len(shown[k]) > 0 and [a["segment"] for a in p.alerts(k)] == [a["segment"] for a in shown[k]]
    assert {a["tier"] for t in range(24) for a in p.alerts(t)} <= {"nearby", "new_storm"}
    assert any(a.get("held") for t in range(24) for a in p.alerts(t))            # hysteresis reached the pack
    assert abs(p.probs(k).max() - max(o[0]["probs"].max() for o in [list(synthetic_storm(E))[k]])) < 0.01
    st = p.segment_state(k)
    assert sum(s["alert"] is not None for s in st) == len(shown[k]) and len(st[0]["p"]) == 3
    assert all(v["verified"] in (True, False, None) for v in p.verify(k)) and any(v["verified"] for t in range(24) for v in p.verify(t))
    xy, now, y = p.stations(k)
    assert xy.shape == (13, 2) and -115 < xy[:, 0].min() and y.shape == (13, 3)


def test_freeze_except_trains_only_gate_and_head():
    """train.trainable: only the named parts keep gradients, and frozen batch-norm layers are returned."""
    import yaml
    from dustahead.models.gated_unet import build_model
    from dustahead.train.train import freeze_except
    cfg = yaml.safe_load(open("configs/default.yaml"))
    cfg["model"]["gate_channels"] = ["static", "physics"]
    m = build_model(cfg)
    bn = freeze_except(m, ["gate.", "unet.head."])
    tr = {n for n, p in m.named_parameters() if p.requires_grad}
    assert tr and all(n.startswith(("gate.", "unet.head.")) for n in tr)
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 20577 + 32 * 3 + 3
    assert len(bn) == 18                          # 9 blocks x 2 batch-norm layers, all in the frozen U-Net
    import pytest
    with pytest.raises(ValueError):
        freeze_except(m, ["nothing."])
