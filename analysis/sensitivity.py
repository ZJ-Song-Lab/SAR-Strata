"""Reproduce the within-orbit sensitivity table and the single/multiple-ship diagnostic."""
import argparse
from pathlib import Path
import numpy as np

from reproduce import TABLES, paired, threshold, sampler, ci, RNG_SEED
from transitions import export


def contrasts(d, count):
    raw = d["target_raw"] > threshold(d["calibration"][:, 0])
    hit = d["target_quotient"] > threshold(d["calibration"][:, 1])
    assert hit.sum() == 456 and len(hit) == len(count) == 704
    assert np.isclose(sum(1. / count.astype(float)), 294)
    x = np.column_stack((d["cv_ship"], d["cv_sea"]))
    h = np.column_stack((hit, raw, d["in_hit"]))
    variants = [(["primary", "raw", "inside"], x, h),
                (["log_variance"], np.column_stack((d["log_ship"], d["log_sea"])), h[:, :1])]
    for key in ("cv_full", "cv_local"):
        variants.append(([key], np.column_stack((x[:, 0], d[key])), h[:, :1]))
    for label, use in (("all", count > 0), ("single", count == 1), ("multiple", count > 1)):
        group = d["group"][use]
        # Recompute tertiles in the specified subset and resample only contributing orbits.
        draw = sampler(group, np.random.default_rng(RNG_SEED))
        boot = [draw() for _ in range(1000)]
        for names, xx, yy in (variants if label == "all" else variants[:1]):
            a, y = xx[use], yy[use]
            point = paired(a, y)
            delta = np.array([paired(a[k], y[k])[-1] for k in boot])
            lo, hi = ci(delta)
            for j, name in enumerate(names):
                row = dict(subset=label, score=name, orbits=len(np.unique(group)), tiles=round(sum(1./count[use].astype(float))),
                           n=len(y), hits=y[:, j].sum(), R_ship=np.ptp(point[:3, j]), R_alt=np.ptp(point[3:6, j]),
                           delta=point[-1, j], lo=lo[j], hi=hi[j], valid=np.isfinite(delta[:, j]).sum())
                print(f"{label:9} {name:13} {row['hits']:3}/{len(y)} {row['R_ship']:.4f} {row['R_alt']:.4f} "
                      f"{point[-1,j]:.4f} [{lo[j]:.4f}, {hi[j]:.4f}] {row['valid']:4}")
                yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Optional CSV file.")
    args = p.parse_args()
    with np.load(TABLES / "tile_counts.npz", allow_pickle=False) as n, np.load(TABLES / "orbit.npz", allow_pickle=False) as d:
        rows = list(contrasts(d, n["boxes"]))
    if args.output:
        export(args.output, rows)
