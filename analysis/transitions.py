"""Reconstruct the assignment matrices and the grouped-window versus matched-box diagnostics."""
import csv
from pathlib import Path
import argparse
import numpy as np

from reproduce import TABLES, EXPECTED, paired, threshold, sampler, ci, RNG_SEED


def export(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def cells(name, a):
    s, b = [np.digitize(a[col], np.quantile(a[col], [1/3, 2/3])) for col in ("cv_ship", "cv_sea")]
    y = a["target_quotient"] > threshold(a["calibration"][:, 1])
    n = np.bincount(3*s+b, minlength=9).reshape(3, 3)
    h = np.bincount(3*s+b, weights=y, minlength=9).astype(int).reshape(3, 3)
    assert h.sum() == EXPECTED[name][0] and n.sum() == len(y)
    for i, col in enumerate(("cv_ship", "cv_sea")):
        assert np.allclose(h.sum(1-i)/n.sum(1-i), [y[[s, b][i] == k].mean() for k in range(3)])
    print(f"{name:10} changed tertile {sum(s != b)}/{len(y)} ({np.mean(s != b):.1%})")
    return [dict(dataset=name, ship_bin=i+1, bg_bin=j+1, n=n[i, j], hits=h[i, j], moved=int(i != j))
            for i in range(3) for j in range(3)]


def grouped(a):
    x = np.column_stack((a["cv_ship"], a["cv_sea"]))
    y = a["target_quotient"] > threshold(a["calibration"][:, 1])
    with np.load(TABLES / "orbit_boxes.npz", allow_pickle=False) as d:
        z = np.column_stack((y, d["yolo11n"], d["yolo26n"]))
    assert len(y) == 704 and len(np.unique(a["group"])) == 12
    draw = sampler(a["group"], np.random.default_rng(RNG_SEED))
    point = paired(x, z)
    rep = []
    for _ in range(1000):
        k = draw()
        rep.append(paired(x[k], z[k])[-1])
    rep = np.array(rep)
    rows = []
    for j, label in enumerate(("window", "yolo11n", "yolo26n")):
        lo, hi = ci(rep[:, j])
        d1, d2 = ci(rep[:, 0] - rep[:, j])
        rows.append(dict(endpoint=label, n=len(z), hits=z[:, j].sum(), rate=z[:, j].mean(),
                         R_ship=np.ptp(point[:3, j]), R_bg=np.ptp(point[3:6, j]),
                         delta=point[-1, j], lo=lo, hi=hi,
                         window_minus_endpoint=point[-1, 0] - point[-1, j],
                         difference_lo=d1, difference_hi=d2))
        print(f"{label:10} delta {point[-1, j]:.4f} [{lo:.4f}, {hi:.4f}]"
              f"   window minus endpoint {point[-1, 0]-point[-1, j]:.4f} [{d1:.4f}, {d2:.4f}]")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Optional folder for the two CSV tables.")
    opts = p.parse_args()
    rows = []
    for name in EXPECTED:
        with np.load(TABLES / (name + ".npz"), allow_pickle=False) as a:
            rows.extend(cells(name, a))
            if name == "orbit":
                results = grouped(a)
    if opts.output:
        opts.output.mkdir(parents=True, exist_ok=True)
        export(opts.output / "transitions.csv", rows)
        export(opts.output / "endpoint_comparison.csv", results)


if __name__ == "__main__":
    main()
