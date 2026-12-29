"""Recompute window CV squared, ship-window tertiles and paired orbit inference."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from corpus import Corpus


SEED = 20261226
METHODS = ("S_a", "S_b")
VARIABLES = ("C_ship", "C_bg")


def power(a):
    return np.power(10., a.astype(np.float64) / 10.).mean(axis=0)


def cv2(z):
    return z.var() / max(z.mean()**2, 1e-18)


def window_log_cv(z):
    # Preserve the float32 feature archive's two rounding steps.
    return float(np.float32(np.log1p(cv2(z.astype(np.float32).astype(np.float64)))))


def fallback(z, boxes):
    keep = np.ones(z.shape, bool)
    for x, y, w, h in boxes:
        keep[max(0, math.floor(y-16)):math.ceil(y+h+16),
             max(0, math.floor(x-16)):math.ceil(x+w+16)] = False
    if keep.sum() < 2:
        raise ValueError("Insufficient pixels outside buffered annotations")
    return cv2(z[keep])


def contrast(z, box):
    x, y, w, h = box
    left = min(max(int(x+w/2)-32, 0), 192)
    top = min(max(int(y+h/2)-32, 0), 192)
    yy, xx = np.ogrid[top:top+64, left:left+64]

    def inside(d):
        return (xx >= x-d) & (xx < x+w+d) & (yy >= y-d) & (yy < y+h+d)

    m = inside(0)
    outside = ~inside(4)
    if outside.sum() < 64:
        outside = ~m
    if not m.any() or not outside.any():
        return np.nan
    return z[m].mean() / max(np.median(z[outside]), 1e-12)


def features(data, w):
    if not np.array_equal(w["role"], np.repeat(["cal", "te", "ship"], [1027, 1705, 704])):
        raise ValueError("Unexpected score roles or ordering")
    for name, role in (("cal", "cal"), ("te", "holdout")):
        expected = data.h0[role]
        if not (np.array_equal(w[name+"_files"], [r[0] for r in expected])
                and np.array_equal(w[name+"_keys"], [r[1] for r in expected])
                and np.array_equal(w[name+"_parents"], [data.groups[r[1]] for r in expected])):
            raise ValueError("Background identities differ from the regenerated split")
    logs = defaultdict(list)
    for key, a in zip(w["te_keys"], data.background("holdout"), strict=True):
        logs[key].append(window_log_cv(power(a)))
    bg = {}
    for k in data.tiles["holdout"]:
        bg[k] = (np.expm1(np.median(logs[k])) if logs[k]
                 else fallback(power(data.image(k)), data.boxes[k]))
    indices = defaultdict(int)
    rows = []
    for i, (k, box, a) in enumerate(data.ships()):
        if (k != w["ship_keys"][i] or data.groups[k] != w["ship_parents"][i]
                or not np.array_equal(box, w["ship_bboxes"][i])):
            raise ValueError(f"Ship identity mismatch at row {i}")
        z = power(a)
        rows.append(dict(key=k, box_idx=indices[k], cluster=data.groups[k], sea_n=len(logs[k]),
                         C_ship=np.expm1(window_log_cv(z)), C_bg=bg[k], Q=contrast(z, box)))
        indices[k] += 1
    return rows


def cutoff(cal, alpha=.01):
    k = math.ceil((len(cal)+1)*(1-alpha))
    return np.sort(cal, axis=0)[k-1] if k <= len(cal) else np.full(2, np.inf)


def rates(v, hits):
    edges = np.quantile(v, [1/3, 2/3])
    labels = np.digitize(v, edges, right=False)
    n = np.bincount(labels, minlength=3)
    positive = np.stack([hits[labels == i].sum(axis=0) for i in range(3)])
    p = positive / np.where(n > 0, n, np.nan)[:, None]
    return labels, edges, n, positive, p


def spread(v, hits):
    return np.ptp(rates(v, hits)[-1], axis=0)


def rho(v, q):
    ok = np.isfinite(q) & (q > 0)
    if ok.sum() < 4:
        return np.nan
    x, y = rankdata(v[ok]), rankdata(q[ok])
    x -= x.mean()
    y -= y.mean()
    den = (x@x) * (y@y)
    return float((x@y) / np.sqrt(den)) if den > 0 else np.nan


def interval(values):
    return np.nanpercentile(values, [2.5, 97.5], axis=0).tolist()


def sample(groups, rng):
    return np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])


def indices(ids):
    return [np.flatnonzero(ids == g) for g in np.unique(ids)]


def analyze(rows, w):
    x, y = [np.asarray([r[name] for r in rows]) for name in VARIABLES]
    q = np.asarray([r["Q"] for r in rows])
    scores = np.column_stack([w[m] for m in METHODS])
    cal, ship = scores[w["role"]=="cal"], scores[w["role"]=="ship"]
    tau = cutoff(cal)
    hits = ship > tau
    for row, (a, b) in zip(rows, hits, strict=True):
        row.update(hit_a=int(a), hit_b=int(b))
    detail = {}
    for name, values in zip(VARIABLES, (x,y)):
        labels, edges, totals, positive, p = rates(values, hits)
        for row, label in zip(rows, labels, strict=True):
            row[name+"_tertile"] = int(label)+1
        detail[name] = dict(cuts=edges.tolist(), counts=totals.tolist(), rho_Q=rho(values, q))
        for j, method in enumerate(METHODS):
            detail[name][method] = dict(hits=positive[:,j].tolist(), rates=p[:,j].tolist(),
                                        R=float(np.ptp(p[:,j])))
    cal_groups, test_groups = indices(w["cal_parents"]), indices(w["ship_parents"])
    if (len(cal_groups), len(test_groups)) != (8, 12):
        raise ValueError("Expected 8 calibration and 12 holdout orbits")
    # For a fixed cutoff, draw the 12 holdout orbits as paired units.
    rng = np.random.default_rng(SEED)
    fixed, corr = [], []
    for _ in range(1000):
        ix = sample(test_groups, rng)
        fixed.append([spread(v[ix], hits[ix]) for v in (x,y)])
        corr.append([rho(v[ix], q[ix]) for v in (x,y)])
    fixed, corr = np.asarray(fixed), np.asarray(corr)
    for j, name in enumerate(VARIABLES):
        detail[name]["rho_Q_ci95"] = interval(corr[:,j])
        for m, method in enumerate(METHODS):
            detail[name][method]["R_ci95"] = interval(fixed[:,j,m])
    # Independently redraw calibration and holdout orbits and refit both cutoffs.
    rng = np.random.default_rng(SEED)
    refit = []
    for _ in range(2000):
        c, ix = sample(cal_groups, rng), sample(test_groups, rng)
        new_hits = ship[ix] > cutoff(cal[c])
        refit.append(spread(x[ix], new_hits) - spread(y[ix], new_hits))
    refit = np.asarray(refit)
    paired = {}
    valid = np.asarray([r["sea_n"] > 0 for r in rows])
    for j, method in enumerate(METHODS):
        delta = fixed[:,0,j] - fixed[:,1,j]
        paired[method] = dict(threshold=float(tau[j]), hits=int(hits[:,j].sum()),
                              delta_R=detail["C_ship"][method]["R"]-detail["C_bg"][method]["R"],
                              fixed_ci95=interval(delta), refit_ci95=interval(refit[:,j]),
                              finite_fixed=int(np.isfinite(delta).sum()),
                              finite_refit=int(np.isfinite(refit[:,j]).sum()))
    paired["S_b"]["omit_orbit_delta_R"] = {}
    for group in np.unique(w["ship_parents"]):
        ok = w["ship_parents"] != group
        paired["S_b"]["omit_orbit_delta_R"][str(group)] = float(
            (spread(x[ok], hits[ok])-spread(y[ok], hits[ok]))[1])
    paired["S_b"]["without_fallback_R"] = {
        name:float(spread(v[valid], hits[valid])[1]) for name, v in zip(VARIABLES, (x,y))}
    return dict(n=len(rows), fallback_tiles=len({r["key"] for r in rows if not r["sea_n"]}),
                fallback_windows=int((~valid).sum()), strata=detail, paired=paired,
                bootstrap=dict(seed=SEED, fixed=1000, refit=2000, unit="orbit"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Directory containing orbit_scores.npz")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    with np.load(args.run/"orbit_scores.npz", allow_pickle=False) as f:
        w = dict(f)
    data = Corpus(args.data, args.workers)
    rows = features(data, w)
    result = analyze(rows, w)
    with (args.run/"orbit_cv.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.run/"orbit_stratification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("S_b delta R", result["paired"]["S_b"]["delta_R"])
    print("Fixed cutoff 95% CI", result["paired"]["S_b"]["fixed_ci95"])
    print("Refitted cutoff 95% CI", result["paired"]["S_b"]["refit_ci95"])


if __name__ == "__main__":
    main()
