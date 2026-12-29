"""Recompute the DSSDD translation control from anonymous numerical ranks.

From the release root run python analysis/translated.py to check the reference
tables. Pass --output DIR to export recalculated tables, including all paired
cluster replicates. See SHIFT.md for the scope and interpretation.
"""
import argparse
import csv
from pathlib import Path

import numpy as np


TABLES = Path(__file__).resolve().parents[1] / "tables"
SETS = {"frozen": (1203, 380), "orbit": (704, 12)}
FEATURES = ("CV2", "Var_log_z")
N_PLACEMENTS = 256
REPEATS = 8
CLUSTER_SEED = 20261226
SCHEDULE_SEED = 20261227


def spread(ranks, hits):
    """Range of hit fractions across tertiles. Assign boundary ties upward."""
    edges = np.quantile(ranks, [1/3, 2/3], method="linear")
    group = np.digitize(ranks, edges)
    counts = np.bincount(group, minlength=3)
    if counts.min() == 0:
        raise ValueError("Empty tertile")
    rates = np.bincount(group, weights=hits, minlength=3) / counts
    return float(np.ptp(rates))


def describe(name, values):
    lo, med, hi = np.quantile(values, [.025, .5, .975], method="linear")
    return {name + "_" + stat: float(x) for stat, x in (
        ("mean", np.mean(values)), ("sd", np.std(values, ddof=1)),
        ("q025", lo), ("median", med), ("q975", hi),
        ("min", np.min(values)), ("max", np.max(values)))}


def read_arrays(data, name):
    n, k = SETS[name]
    ranks, hits, groups, coverage = (data[name + "_" + key]
                                    for key in ("ranks", "hits", "groups", "coverage"))
    if (ranks.shape != (2, N_PLACEMENTS + 2, n) or ranks.dtype.kind != "u"
            or ranks.max() >= n or hits.shape != (n,) or not np.isin(hits, [0, 1]).all()
            or groups.shape != (n,) or not np.array_equal(np.unique(groups), np.arange(k))
            or coverage.shape != (3, N_PLACEMENTS)
            or not np.all((coverage >= 0) & (coverage <= 1))):
        raise ValueError("Unexpected input in " + name)
    return ranks, hits, groups, coverage


def resample(groups):
    """Balance placement sets and attach a whole-cluster resample to each one."""
    group_rows = [np.flatnonzero(groups == i) for i in np.unique(groups)]
    k = len(group_rows)
    placements = np.repeat(np.arange(N_PLACEMENTS), REPEATS)
    schedule = np.random.default_rng(SCHEDULE_SEED).permutation(placements)
    rng = np.random.default_rng(CLUSTER_SEED)
    for b, draw in enumerate(schedule):
        indices = np.concatenate([group_rows[i] for i in rng.integers(k, size=k)])
        yield b, int(draw), indices


def analyze(name, arrays):
    ranks, hits, groups, coverage = arrays
    summaries, placements, joint = [], [], []
    for label, matrix in zip(FEATURES, ranks):
        unmasked, real = matrix[:2]
        shifted = matrix[2:]
        r0, r1 = spread(unmasked, hits), spread(real, hits)
        r = np.array([spread(values, hits) for values in shifted])
        for m, x in enumerate(r):
            placements.append(dict(dataset=name, feature=label, draw=m, n=len(hits),
                                   R_ship=r0, R_real=r1, R_shift=x,
                                   shift_minus_real=x-r1, ship_minus_shift=r0-x,
                                   mean_union_coverage=coverage[0,m],
                                   mean_target_coverage=coverage[1,m],
                                   fraction_union_overlap=coverage[2,m]))
        differences = []
        for b, m, ix in resample(groups):
            # Duplicate copies of a cluster inherit the same placement per case.
            a = spread(real[ix], hits[ix])
            x = spread(shifted[m,ix], hits[ix])
            differences.append(x-a)
            joint.append(dict(dataset=name, feature=label, replicate=b, draw=m, n=len(ix),
                              R_shift=x, R_real=a, shift_minus_real=x-a))
        summaries.append(dict(
            dataset=name, feature=label, n=len(hits), groups=len(np.unique(groups)),
            hits=int(hits.sum()), placements=len(r), joint_replicates=len(differences),
            R_ship=r0, R_real=r1, n_shift_at_or_below_real=int(np.sum(r <= r1)),
            mean_union_coverage=float(coverage[0].mean()),
            mean_target_coverage=float(coverage[1].mean()),
            fraction_union_overlap=float(coverage[2].mean()),
            **describe("R_shift", r), **describe("shift_minus_real", r-r1),
            **describe("joint_shift_minus_real", differences)))
    return summaries, placements, joint


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(path, observed):
    with path.open(newline="", encoding="utf-8") as stream:
        expected = list(csv.DictReader(stream))
    if len(observed) != len(expected) or set(observed[0]) != set(expected[0]):
        raise ValueError("Reference dimensions differ in " + path.name)
    for i, (row, ref) in enumerate(zip(observed, expected)):
        for key, value in row.items():
            if isinstance(value, str):
                matches = value == ref[key]
            else:
                matches = abs(float(value) - float(ref[key])) <= 1e-12
            if not matches:
                raise ValueError(f"Reference mismatch in {path.name}, row {i+1}, field {key}")
    print(f"Verified {len(observed)} rows of {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Export tables instead of checking references")
    args = parser.parse_args()
    files = {"shift_summary.csv": [], "shift_draws.csv": [], "shift_joint.csv": []}
    with np.load(TABLES / "shift_inputs.npz", allow_pickle=False) as data:
        for name in SETS:
            results = analyze(name, read_arrays(data, name))
            for rows, computed in zip(files.values(), results):
                rows.extend(computed)
    for v in files["shift_summary.csv"]:
        print(f"{v['dataset']:6s} {v['feature']:10s}  unmasked {v['R_ship']:.4f}  "
              f"real {v['R_real']:.4f}  shifted median {v['R_shift_median']:.4f} "
              f"[{v['R_shift_q025']:.4f}, {v['R_shift_q975']:.4f}]  "
              f"joint contrast [{v['joint_shift_minus_real_q025']:.4f}, "
              f"{v['joint_shift_minus_real_q975']:.4f}]")
    if args.output is None:
        for file in ("shift_summary.csv", "shift_draws.csv"):
            verify(TABLES / file, files[file])
    else:
        args.output.mkdir(exist_ok=True, parents=True)
        for file, rows in files.items():
            save(args.output / file, rows)
            print(f"Wrote {len(rows)} rows of {file}")


if __name__ == "__main__":
    main()
