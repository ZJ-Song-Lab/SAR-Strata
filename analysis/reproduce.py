"""Recover paired rates, intervals, sensitivities and negative controls from derived arrays."""
import argparse
import csv
from pathlib import Path
import numpy as np

TABLES = Path(__file__).resolve().parents[1] / "tables"
RNG_SEED = 20261226
EXPECTED = {
    "original": (768, 2166, 17, .652, .520, .732),
    "orbit": (456, 1705, 25, .580, .418, .713),
    "hrsid": (499, 5514, 39, .117, .006, .193),
    "ssdd": (94, 1212, 14, -.059, -.111, .007),
}


def threshold(cal, alpha=.01):
    k = int(np.ceil((len(cal) + 1) * (1 - alpha)))
    return np.sort(cal, axis=0)[k - 1] if k <= len(cal) else np.inf


def profile(value, hit):
    labels = np.digitize(value, np.quantile(value, [1/3, 2/3]))
    counts = np.bincount(labels, minlength=3)
    rates = np.array([hit[labels == j].mean(axis=0) if counts[j] else
                      np.full(hit.shape[1], np.nan) for j in range(3)])
    return counts, rates


def paired(features, hit):
    a, b = [profile(v, hit)[1] for v in features.T]
    return np.vstack((a, b, np.ptp(a, axis=0) - np.ptp(b, axis=0)))


def sampler(labels, rng, universe=None):
    keys = np.unique(labels) if universe is None else universe
    blocks = [np.flatnonzero(labels == i) for i in keys]

    def sample():
        pick = rng.integers(len(keys), size=len(keys))
        return np.concatenate([blocks[j] for j in pick])
    return sample


def ci(x):
    return np.nanpercentile(x, (2.5, 97.5), axis=0)


def recalibration(a, x):
    # Sample the full population of test groups, including background-only groups.
    rng = np.random.default_rng(RNG_SEED)
    calibration = sampler(a["calibration_group"], rng)
    target = sampler(a["group"], rng, np.union1d(a["group"], a["background_group"]))
    data = []
    for _ in range(2000):
        t = threshold(a["calibration"][calibration(), 1])
        k = target()
        hit = a["target_quotient"][k, None] > t
        data.append(paired(x[k], hit)[-1, 0])
    return ci(data)


def results(dataset, a):
    x = np.column_stack([a["cv_ship"], a["cv_sea"]])
    group = a["group"]
    hits, rows = [], []
    for field in ("quotient", "raw", "nopad", "seed20261230", "seed20261231"):
        if "target_" + field not in a:
            continue
        alpha_list = (.01, .005, .02, .05) if field == "quotient" else (.01,)
        if field in ("raw", "quotient"):
            cal = a["calibration"][:, int(field == "quotient")]
        else:
            cal = a["cal_" + field]
        for alpha in alpha_list:
            t = threshold(cal, alpha)
            hits.append(a["target_" + field] > t)
            rows.append(dict(dataset=dataset, score=field, alpha=alpha, threshold=t,
                             background_n=len(a["background_" + field]),
                             background_hits=int(np.sum(a["background_" + field] > t))))
    for field in sorted(a):
        if field.startswith("box_") or field == "in_hit":
            hits.append(a[field].astype(bool))
            rows.append(dict(dataset=dataset, score=field, alpha="", threshold="",
                             background_n="", background_hits=""))
    y = np.column_stack(hits)
    point = paired(x, y)
    draw = sampler(group, np.random.default_rng(RNG_SEED))
    boot = []
    for _ in range(1000):
        k = draw()
        boot.append(paired(x[k], y[k]))
    boot = np.array(boot)
    lo, hi = ci(boot)
    labels = ["ship_low", "ship_mid", "ship_high", "bg_low", "bg_mid", "bg_high", "delta"]
    sizes = np.concatenate([profile(u, y)[0] for u in x.T])
    for i, row in enumerate(rows):
        row.update(n=len(y), hits=int(y[:, i].sum()), groups=len(np.unique(group)),
                   R_ship=np.ptp(point[:3, i]), R_bg=np.ptp(point[3:6, i]),
                   valid=int(np.isfinite(boot[:, -1, i]).sum()))
        for j, name in enumerate(labels):
            if j < 6:
                row[name + "_n"] = int(sizes[j])
            row.update({name: point[j, i], name+"_lo": lo[j, i], name+"_hi": hi[j, i]})
    r = rows[0]
    check = [r[k] for k in ("hits", "background_n", "background_hits", "delta", "delta_lo", "delta_hi")]
    np.testing.assert_array_equal(np.round(check, 3), EXPECTED[dataset])
    print(f"{dataset:10} {r['hits']:4}/{len(y):4}   R {r['R_ship']:.4f} -> {r['R_bg']:.4f}"
          f"   delta {r['delta']:.4f} [{r['delta_lo']:.4f}, {r['delta_hi']:.4f}]")
    if dataset == "orbit":
        refit = recalibration(a, x)
        np.testing.assert_array_equal(refit.round(3), [.199, .708])
        print("   Refit interval", refit.round(4))
        loo = [paired(x[group != g], y[group != g, :1])[-1, 0] for g in np.unique(group)]
        print("   Leave-one-orbit range", np.round([min(loo), max(loo)], 4))
        mask = a["sea_n"] > 0
        print("   Excluding fallback", mask.sum(), "rate ranges",
              np.round([np.ptp(profile(v[mask], y[mask, :1])[1]) for v in x.T], 4))
        for name in ("cv_local", "cv_full", "cv_grid8", "cv_grid16", "cv_grid32", "cv_blind"):
            print(f"   {name:12} R {np.ptp(profile(a[name], y[:, :1])[1]):.4f}")
        np.testing.assert_array_equal(a["in_hit"] | a["out_hit"], y[:, 0])
        print("   Neither, outside, inside, both", np.bincount(2*a["in_hit"]+a["out_hit"]))
        for j, name in enumerate(("nopad", "seed20261230", "seed20261231"), start=5):
            row = rows[j]
            if row["score"] != name:
                raise ValueError("Missing fit " + name)
            diff = boot[:, -1, j] - boot[:, -1, 0]
            print(f"   {name:16} delta change {row['delta']-rows[0]['delta']:+.4f}", ci(diff).round(4))
        np.testing.assert_array_equal(np.round([rows[j]["delta"] for j in range(5, 9)], 3),
                                      [.597, .563, .614, .616])
        for r in rows[5:]:
            print(f"   {r['score']:16} {r['hits']}   delta {r['delta']:.4f} "
                  f"[{r['delta_lo']:.4f}, {r['delta_hi']:.4f}]")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="optional CSV destination")
    opts = parser.parse_args()
    rows = []
    for name in EXPECTED:
        with np.load(TABLES / (name + ".npz"), allow_pickle=False) as data:
            rows.extend(results(name, dict(data)))
    if opts.output:
        with opts.output.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
