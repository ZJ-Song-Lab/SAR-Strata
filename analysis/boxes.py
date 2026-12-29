"""Recompute paired object-recall contrasts on the original DSSDD test tiles."""
import argparse
import csv
from pathlib import Path

import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "tables"
MODELS = ("L2", "L1", "A_no_theta", "A_no_quotient", "A_no_cfar",
          "yolov8n", "yolov8s", "yolo11n", "yolo11s")
SEEDS = (20261226, 20261227, 20261228)
METRICS = ("Recall50", "R_ship", "R_bg", "delta_R", "AP50", "AP50_95")
B = 1000


def stats(features, hits):
    ranges = []
    for v in features.T:
        labels = np.digitize(v, np.quantile(v, [1/3, 2/3]))
        if np.bincount(labels, minlength=3).min() == 0:
            raise ValueError("An empty tertile prevents calculation of the range")
        rates = [hits[labels == j].mean(axis=0) for j in range(3)]
        ranges.append(np.ptp(rates, axis=0))
    return np.column_stack((hits.mean(axis=0), *ranges, ranges[0] - ranges[1]))


def calculate(original):
    with np.load(TABLES/"boxes.npz", allow_pickle=False) as z:
        hits, ap, summary = z["hits"], z["AP"], z["AP_summary"]
    if hits.shape != (9, 3, 1203) or not np.isin(hits, [0, 1]).all():
        raise ValueError("Unexpected matched detection array")
    if ap.shape != (9, 3, 2) or not np.all((0 <= ap) & (ap <= 1)):
        raise ValueError("Unexpected AP archive")
    np.testing.assert_allclose(np.stack((ap.mean(1), ap.std(1, ddof=1)), axis=2),
                               summary, rtol=0, atol=1e-12)
    with np.load(original, allow_pickle=False) as z:
        x = np.column_stack((z["cv_ship"], z["cv_sea"]))
        groups = z["group"]
        for i, name in enumerate(MODELS):
            for j, seed in enumerate(SEEDS):
                key = f"box_{name}_{seed}"
                if key in z:
                    np.testing.assert_array_equal(z[key], hits[i,j])
    if x.shape != (1203, 2) or not np.isfinite(x).all() or groups.shape != (1203,):
        raise ValueError("Unexpected original feature array")
    tiles = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    if len(tiles) != 380:
        raise ValueError("Expected 380 original test tiles")
    y = hits.reshape(27, 1203).T
    point = stats(x, y)
    rng = np.random.default_rng(20261226)
    boot = []
    for _ in range(B):
        sampled = rng.integers(len(tiles), size=len(tiles))
        ix = np.concatenate([tiles[i] for i in sampled])
        boot.append(stats(x[ix], y[ix]))
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    rows = []
    for i, name in enumerate(MODELS):
        v = np.column_stack((point[3*i:3*i+3], ap[i]))
        mean = np.r_[v[:,:4].mean(0), summary[i,:,0]]
        sd = np.r_[v[:,:4].std(0, ddof=1), summary[i,:,1]]
        print(f"{name:14s} " + "  ".join(f"{a:.4f} ({b:.4f})" for a, b in zip(mean, sd)))
        for j, seed in enumerate(SEEDS):
            k = i*3+j
            r = dict(model=name, seed=seed, n=len(y), tiles=len(tiles),
                     hits=int(y[:,k].sum()), bootstrap=B)
            for l, metric in enumerate(METRICS):
                r[metric] = v[j,l]
                if l < 4:
                    r[metric+"_lo"], r[metric+"_hi"] = lo[k,l], hi[k,l]
            rows.append(r)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, default=TABLES/"original.npz")
    p.add_argument("--output", type=Path, help="Export per-fit CSV instead of checking boxes.csv")
    args = p.parse_args()
    print("Three-seed means (sample SD):", *METRICS)
    rows = calculate(args.original)
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return
    with (TABLES/"boxes.csv").open(newline="", encoding="utf-8") as stream:
        ref = list(csv.DictReader(stream))
    if len(ref) != len(rows) or set(ref[0]) != set(rows[0]):
        raise ValueError("Reference table has a different shape")
    for row, saved in zip(rows, ref):
        if row["model"] != saved["model"]:
            raise ValueError("Model order differs")
        for col in row.keys()-{"model"}:
            if not np.isclose(row[col], float(saved[col]), rtol=0, atol=1e-12):
                raise ValueError(f"Mismatch in {col} for {row['model']} {row['seed']}")
    print("Verified all 27 rows in boxes.csv.")


if __name__ == "__main__":
    main()
