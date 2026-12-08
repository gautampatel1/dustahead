"""Step 39: RECALIBRATION - does a stated chance of dust mean what it says, and can a simple map fix it?

    python3 scripts/39_recalibrate.py --runs runs/gated_unet_v8 runs/gated_unet_v8_fold1 --out results/recalibration_v8.json

A forecast is calibrated when, of all the times it said 60 %, dust followed 60 % of the time. Calibration changes
no ranking (every map tested here is monotone), so it cannot add skill; it makes the number shown to a driver honest
and it moves which forecasts cross a fixed alert cutoff.

Reads the stored validation predictions of each run (eval_val_preds.npz, key p_model_raw = the network's own output,
numpy only, no torch). ASOS stations (Automated Surface Observing System). Each map is fitted on four fifths of the
EVENTS and applied to the remaining fifth, five times, so every number below is out of sample by storm:

  none                  the raw output
  temperature           logit / T                       one number
  platt                 a * logit + b                   two numbers (Platt 1999)
  isotonic              any non-decreasing step map      (pool-adjacent-violators)
  platt_by_situation    a Platt map for "dust already reported within 50 km" and another for "no dust within
                        50 km"; which one applies is known at forecast time from the station reports

Reported per lead, runs pooled: Brier score, the reliability table (stated chance against observed frequency), the
calibration gap above 10 % (sample-weighted mean |stated - observed| over the bins from 0.1 up; the bin below 0.1
holds 99 % of the rows and would hide everything), and CSI (Critical Success Index) at the 0.5 cutoff for all cases
and for onsets (no dust within 50 km at forecast time), with POD (Probability of Detection) and FAR (False Alarm Ratio).
"""
import argparse
import json
from pathlib import Path

import numpy as np

EDGES = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0000001])
EPS = 1e-6


def logit(p):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit_temperature(p, y):
    z = logit(p)
    grid = np.exp(np.linspace(np.log(0.3), np.log(5.0), 60))
    nll = [-(y * np.log(np.clip(sig(z / T), EPS, 1)) + (1 - y) * np.log(np.clip(1 - sig(z / T), EPS, 1))).mean() for T in grid]
    T = float(grid[int(np.argmin(nll))])
    return lambda q: sig(logit(q) / T)


def fit_platt(p, y, iters=60):
    """Logistic regression of y on logit(p): Newton's method with step halving (two parameters)."""
    X = np.stack([logit(p), np.ones(len(p))], 1)
    nll = lambda w: -(y * np.log(np.clip(sig(X @ w), EPS, 1)) + (1 - y) * np.log(np.clip(1 - sig(X @ w), EPS, 1))).mean()
    w = np.array([1.0, 0.0])
    cur = nll(w)
    for _ in range(iters):
        m = sig(X @ w)
        g = X.T @ (m - y) / len(y)
        H = (X * (m * (1 - m))[:, None]).T @ X / len(y) + 1e-8 * np.eye(2)
        step, t = np.linalg.solve(H, g), 1.0
        while t > 1e-4 and nll(w - t * step) > cur:
            t /= 2
        w = w - t * step
        new = nll(w)
        if cur - new < 1e-12:
            break
        cur = new
    a, b = float(w[0]), float(w[1])
    return lambda q: sig(a * logit(q) + b)


def fit_isotonic(p, y):
    """Pool-adjacent-violators: the non-decreasing step function closest to y in squared error."""
    o = np.argsort(p, kind="stable")
    xs, ys = p[o].astype(np.float64), y[o].astype(np.float64)
    # pre-pool exact ties and the huge mass of near-zero forecasts into 2,000 quantile blocks (keeps the loop short)
    cuts = np.unique(np.linspace(0, len(xs), 2001).astype(int))
    bx = np.array([xs[a:b].mean() for a, b in zip(cuts[:-1], cuts[1:])])
    by = np.array([ys[a:b].mean() for a, b in zip(cuts[:-1], cuts[1:])])
    bw = np.diff(cuts).astype(np.float64)
    vals, wts, xsum = [], [], []
    for x, v, w in zip(bx, by, bw):
        vals.append(v); wts.append(w); xsum.append(x * w)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w2 = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w2
            xsum[-2] += xsum[-1]; wts[-2] = w2
            vals.pop(); wts.pop(); xsum.pop()
    cx = np.array(xsum) / np.array(wts)
    cv = np.array(vals)
    return lambda q: np.interp(q.astype(np.float64), cx, cv)


def by_situation(fit):
    def f(p, y, g):
        m = {s: fit(p[g == s], y[g == s]) for s in (False, True)}
        def apply(q, gq):
            out = np.empty(len(q))
            for s in (False, True):
                out[gq == s] = m[s](q[gq == s])
            return out
        return apply
    return f


def scores(p, t, thr=0.5):
    a = p >= thr
    h = int((a & t).sum())
    return dict(csi=h / max(int((a | t).sum()), 1), pod=h / max(int(t.sum()), 1), far=1 - h / max(int(a.sum()), 1), alerts=int(a.sum()))


def reliability(p, t):
    rows, gap, n_hi = [], 0.0, 0
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (p >= lo) & (p < hi)
        n = int(m.sum())
        rows.append(dict(bin=f"{lo:.1f}-{min(hi, 1.0):.1f}", n=n, stated=float(p[m].mean()) if n else None, observed=float(t[m].mean()) if n else None))
        if lo >= 0.1 and n:
            gap += n * abs(p[m].mean() - t[m].mean()); n_hi += n
    return rows, (gap / n_hi if n_hi else None), n_hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--key", default="p_model_raw")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    methods = ["none", "temperature", "platt", "isotonic", "platt_by_situation"]
    out = dict(runs=a.runs, key=a.key, cv_folds=a.folds, leads={})
    for l, lead in enumerate((15, 30, 60)):
        P = {m: [] for m in methods}
        Y, G = [], []
        for r in a.runs:
            z = np.load(Path(r) / "eval_val_preds.npz", allow_pickle=True)
            keep = (z["src"] == 0) & (z["y"][:, l] >= 0)
            p, y, g, ev = z[a.key][keep, l].astype(np.float64), z["y"][keep, l].astype(np.float64), z["genesis"][keep], z["event"][keep]
            events = np.unique(ev)
            fold_of = {e: i % a.folds for i, e in enumerate(events)}
            f = np.array([fold_of[e] for e in ev])
            cal = {m: np.empty(len(p)) for m in methods}
            for k in range(a.folds):
                tr, te = f != k, f == k
                cal["none"][te] = p[te]
                cal["temperature"][te] = fit_temperature(p[tr], y[tr])(p[te])
                cal["platt"][te] = fit_platt(p[tr], y[tr])(p[te])
                cal["isotonic"][te] = fit_isotonic(p[tr], y[tr])(p[te])
                cal["platt_by_situation"][te] = by_situation(fit_platt)(p[tr], y[tr], g[tr])(p[te], g[te])
            for m in methods:
                P[m].append(cal[m])
            Y.append(y); G.append(g)
        Y, G = np.concatenate(Y) == 1, np.concatenate(G)
        res = dict(n=int(len(Y)), n_pos=int(Y.sum()), n_pos_onset=int((Y & G).sum()), methods={})
        print(f"+{lead} min: {len(Y):,} station-times, {int(Y.sum())} with dust ({int((Y & G).sum())} onsets)")
        for m in methods:
            p = np.clip(np.concatenate(P[m]), 0, 1)
            rel, gap, n_hi = reliability(p, Y)
            s_all, s_on = scores(p, Y), scores(p[G], Y[G])
            res["methods"][m] = dict(brier=float(((p - Y) ** 2).mean()), gap_above_10pct=gap, n_above_10pct=n_hi, reliability=rel, all_05=s_all, onset_05=s_on)
            print(f"  {m:19s} Brier {res['methods'][m]['brier']:.5f}  gap>=0.1 {gap if gap is not None else float('nan'):.3f} (n {n_hi})  "
                  f"all@0.5 CSI {s_all['csi']:.3f} POD {s_all['pod']:.2f} FAR {s_all['far']:.2f}  onset@0.5 CSI {s_on['csi']:.3f} POD {s_on['pod']:.2f} FAR {s_on['far']:.2f}  | "
                  + "  ".join(f"{x['bin']}: {x['stated']:.2f}->{x['observed']:.2f} ({x['n']})" for x in rel[1:] if x["n"]))
        out["leads"][str(lead)] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
