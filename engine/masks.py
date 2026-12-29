"""Rebuild the orbit mask control from local DSSDD TIFFs and XML on CPU."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np

from check_reference import TARGET_IDS
from corpus import N, metadata, tile_db

HERE = Path(__file__).resolve().parent
TABLES = HERE.parent / "tables"
SEED = 20261226
DRAWS = 256
FEATURES = ("CV2", "Var_log_z")


def exact(z):
    return np.array([z.var()/max(z.mean()**2, 1e-18), np.log(z.clip(min=1e-12)).var()])


def shifted_features(z, removed, focal, seed):
    """One nonzero torus shift per placement set. Include overlaps without retries."""
    offset = np.random.default_rng(seed).integers(1, N*N, size=DRAWS)
    keep = ~removed
    n = int(keep.sum())
    if n < 64 or not focal.any() or (focal & keep).any():
        raise ValueError("Invalid retained area or focal box")
    # Circular correlation with the retained mask gives sum_x a(x) keep(x-t).
    log = np.log(z.clip(min=1e-12))
    log -= log.mean()
    planes = np.stack((z, z*z, log, log*log, removed, focal))
    cross = np.fft.rfft2(planes) * np.conj(np.fft.rfft2(keep))
    values = np.fft.irfft2(cross, s=(N,N), axes=(-2,-1)).reshape(6, -1)[:,offset]
    mean, sq, logmean, logsq = values[:4]/n
    shifted = np.stack(((sq-mean**2)/np.maximum(mean**2, 1e-18), logsq-logmean**2))
    area = np.array([[removed.sum()], [focal.sum()]])
    overlap = np.rint(area-values[4:]).astype(int)
    if np.any(overlap < 0) or np.any(overlap > area):
        raise ValueError("Invalid overlap count")
    # Use direct sums if retaining a tiny fraction of energy risks cancellation.
    unstable = ((values[1] < 1e-6*planes[1].sum()) | np.any(shifted < 0, axis=0)
                | ~np.isfinite(shifted).all(axis=0))
    for i in np.unique(np.r_[0, DRAWS//2, DRAWS-1, np.flatnonzero(unstable)]):
        displaced = np.roll(removed, divmod(int(offset[i]), N), axis=(0,1))
        direct = exact(z[~displaced])
        if unstable[i]:
            shifted[:,i] = direct
        np.testing.assert_allclose(shifted[:,i], direct, rtol=1e-6, atol=1e-10)
        np.testing.assert_array_equal(overlap[:,i], [(displaced&removed).sum(), (displaced&focal).sum()])
    # The archived unmasked feature used float32 intensity and log(1+CV2).
    base = exact(z.astype(np.float32).astype(np.float64))
    base[0] = np.expm1(float(np.float32(np.log1p(base[0]))))
    features = np.column_stack((base, exact(z[keep]), shifted))
    coverage = np.vstack((overlap/area, overlap[0] > 0))
    return features, coverage


def rebuild(root):
    roles = json.loads((HERE/"orbit_roles.json").read_text(encoding="utf-8"))
    tiles = roles["tiles"]["holdout"]
    expected = set(roles["orbits"]["holdout"])
    if len(tiles) != 294 or len(expected) != 12:
        raise ValueError("Expected the fixed 12-orbit holdout")
    ids, boxes, groups, features, coverage = [], [], [], [], []
    seeds = set()
    for key in tiles:
        group, annotations = metadata(root, key)
        if group not in expected:
            raise ValueError("Holdout orbit differs from XML")
        db = tile_db(root/"originalTIF"/(key+".tif"))
        z = np.power(10., db.astype(np.float64)/10.).mean(axis=0)
        labels = np.zeros(z.shape, bool)
        for box in annotations:
            if not np.array_equal(box, np.rint(box)):
                raise ValueError("Expected integer horizontal boxes")
            x, y, w, h = map(int, box)
            labels[max(y,0):max(y+h,0), max(x,0):max(x+w,0)] = True
        for j, box in enumerate(annotations):
            x, y, w, h = box
            left = min(max(int(x+w/2)-N//2,0), z.shape[1]-N)
            top = min(max(int(y+h/2)-N//2,0), z.shape[0]-N)
            region = np.s_[top:top+N, left:left+N]
            yy, xx = np.ogrid[top:top+N, left:left+N]
            focal = (xx>=x)&(xx<x+w)&(yy>=y)&(yy<y+h)
            seed = SEED + zlib.crc32(f"{key}|{j}".encode("utf-8"))
            if seed in seeds:
                raise ValueError("Duplicate shift seed")
            seeds.add(seed)
            f, c = shifted_features(z[region], labels[region], focal, seed)
            features.append(f)
            coverage.append(c)
            ids.append(key)
            groups.append(group)
            boxes.append(box)
    packed = ("\n".join(ids)+"\n").encode("ascii") + np.asarray(boxes, dtype="<f8").tobytes()
    if len(ids)!=704 or sha256(packed).hexdigest()!=TARGET_IDS or set(groups)!=expected:
        raise ValueError("Unexpected annotation identities, order or orbit membership")
    return np.asarray(ids), np.asarray(boxes), np.asarray(groups), np.stack(features, axis=2), np.mean(coverage, axis=0)


def decisions(scores, keys, boxes, groups, features):
    with np.load(scores, allow_pickle=False) as a:
        if "S_b" in a:
            for col, ref in (("ship_keys",keys), ("ship_bboxes",boxes), ("ship_parents",groups)):
                if not np.array_equal(a[col],ref):
                    raise ValueError("Unexpected score ordering in " + col)
            cal = a["S_b"][a["role"]=="cal"]
            target = a["S_b"][a["role"]=="ship"]
        else:
            np.testing.assert_array_equal(a["group"], np.unique(groups,return_inverse=True)[1])
            for i, key in enumerate(("cv_ship","log_ship")):
                np.testing.assert_allclose(a[key], features[i,0], rtol=1e-10, atol=1e-11)
            cal = a["calibration"][:,1]
            target = a["target_quotient"]
        if len(cal)!=1027 or len(target)!=704 or not np.isfinite(np.r_[cal,target]).all():
            raise ValueError("Unexpected calibration or target scores")
        tau = float(np.sort(cal)[1017])
        if "tau" in a and float(a["tau"])!=tau:
            raise ValueError("The supplied threshold differs from pooled calibration")
    return target>tau


def spread(v,hit):
    group = np.digitize(v, np.quantile(v,[1/3,2/3]))
    count = np.bincount(group,minlength=3)
    if count.min()==0:
        raise ValueError("Empty tertile")
    return float(np.ptp(np.bincount(group,hit,minlength=3)/count))


def rows(features, coverage, hit):
    for label, values in zip(FEATURES,features):
        ship, real = [spread(v,hit) for v in values[:2]]
        r = np.array([spread(v,hit) for v in values[2:]])
        lo, med, hi = np.quantile(r,[.025,.5,.975])
        print(f"{label}  unmasked {ship:.5f}  annotated {real:.5f}  "
              f"shifted median {med:.5f} [{lo:.5f}, {hi:.5f}]")
        for i, x in enumerate(r):
            yield dict(dataset="orbit", feature=label, draw=i, n=len(hit), R_ship=ship,
                       R_real=real, R_shift=x, shift_minus_real=x-real, ship_minus_shift=ship-x,
                       mean_union_coverage=coverage[0,i], mean_target_coverage=coverage[1,i],
                       fraction_union_overlap=coverage[2,i])


def compare(obs):
    with (TABLES/"shift_draws.csv").open(encoding="utf-8",newline="") as stream:
        ref = {(r["feature"],int(r["draw"])):r for r in csv.DictReader(stream) if r["dataset"]=="orbit"}
    if len(ref)!=len(obs):
        raise ValueError("Different number of reference draws")
    changed, maximum = 0, 0.
    for r in obs:
        target = ref[r["feature"],r["draw"]]
        for col in ("n","mean_union_coverage","mean_target_coverage","fraction_union_overlap"):
            if abs(r[col]-float(target[col])) > 1e-12:
                raise ValueError(f"Geometry differs in column {col}")
        error = max(abs(r[c]-float(target[c])) for c in
                    ("R_ship","R_real","R_shift","shift_minus_real","ship_minus_shift"))
        maximum = max(maximum,error)
        changed += int(error>1e-12)
    print(f"All {len(obs)} coverage rows match. Different outcome rows: {changed}. Max difference: {maximum:.3g}.")
    return changed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="DSSDD root with originalTIF and annotations")
    p.add_argument("--scores",type=Path,help="Optional engine orbit_scores.npz in place of tables/orbit.npz")
    p.add_argument("--output",type=Path,help="Optional new aggregate CSV file")
    p.add_argument("--strict",action="store_true",help="Require matching outcomes even with local scores")
    args = p.parse_args()
    ids, boxes, groups, values, coverage = rebuild(args.data)
    hit = decisions(args.scores or TABLES/"orbit.npz", ids, boxes, groups, values)
    print(f"Verified {len(ids)} ordered targets across 12 orbits. Total hits: {hit.sum()}.")
    output = list(rows(values, coverage, hit))
    changed = compare(output)
    if changed and (args.strict or args.scores is None):
        raise ValueError("One or more outcomes differ from the published reference")
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(output[0]))
            writer.writeheader()
            writer.writerows(output)


if __name__=="__main__":
    main()
