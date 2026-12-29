"""Compare a local run's ordered identities and decisions to the reference run."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

TARGET_IDS = "00354854dea249f126bd882a7874bcf230280d6d0ac2728d1ea619ed36162149"
FEATURES = "1a945d17bf921789b3f920e45ae90900193062c325e5a71d68ab9a6c05ed73ad"
RAW_SCORES = "e6bc2338532d99ea40db0fccb1bbca12cbd41ffb31123df88594ecc69d824ced"
DECISIONS = {
    "all_cal_windows": {
        "S_a":"66391acaced18ad1061771bd6ff340e76a32a5a1b81488eb5f8e429fb2a8cf9d",
        "S_b":"b0bac31900278ec4498859384d78250c4c966f3e0d8082965e6745c496a4baba",
    },
    "one_per_cal_tile": {
        "S_a":"41642bbf62546fc878e4371434c32232f2c6518558eb16c8b4acab0c9dd0fcbc",
        "S_b":"04bd000282ee2218fc0f023893ac10a736b3bba9720e62e00283faa55b7a976b",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--strict", action="store_true", help="Also require identical learned decisions")
    parser.add_argument("--strata", action="store_true", help="Verify stratify.py outputs too")
    args = parser.parse_args()
    with np.load(args.directory/"orbit_scores.npz", allow_pickle=False) as f:
        w = dict(f)
    report = json.loads((args.directory/"orbit_summary.json").read_text(encoding="utf-8"))
    ids = ("\n".join(w["ship_keys"]) + "\n").encode("ascii")
    ids += w["ship_bboxes"].astype("<f8").tobytes()
    if sha256(ids).hexdigest() != TARGET_IDS:
        raise ValueError("Holdout image IDs, box coordinates or ordering differ")
    print("Ordered holdout identities match for all 704 annotations.")
    if sha256(w["S_a"].astype("<f4").tobytes()).hexdigest() != RAW_SCORES:
        raise ValueError("Raw score vector differs from the reference")
    print("All 3,436 raw window scores match.")
    failed = []
    for mode, expected in DECISIONS.items():
        for name, digest in expected.items():
            tau = report["metrics"][mode][name]["tau"]
            flags = (w[name][w["role"] != "cal"] > tau).astype("u1")
            ok = sha256(flags.tobytes()).hexdigest() == digest
            print(mode, name, "identical decisions" if ok else "different decisions")
            if not ok and (args.strict or name == "S_a"):
                failed.append((mode, name))
    if failed:
        raise ValueError(f"Reference mismatch in {failed}")
    if args.strata:
        with (args.directory/"orbit_cv.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        x = np.array([[float(r[k]) for k in ("C_ship","C_bg","Q")] for r in rows], dtype="<f8")
        if x.shape != (704, 3) or sha256(x.tobytes()).hexdigest() != FEATURES:
            raise ValueError("The ordered feature matrix differs from the reference")
        print("C_ship, C_bg and Q match for all 704 windows.")
        s = json.loads((args.directory/"orbit_stratification.json").read_text(encoding="utf-8"))
        if args.strict:
            for key, hits, n in (("C_ship", [69,157,230], [235,234,235]),
                                 ("C_bg", [150,141,165], [233,236,235])):
                t = s["strata"][key]
                if t["counts"] != n or t["S_b"]["hits"] != hits:
                    raise ValueError("Different counts in " + key)
                np.testing.assert_allclose(t["S_b"]["rates"], np.divide(hits,n), rtol=0, atol=1e-12)
            v = s["paired"]["S_b"]
            np.testing.assert_allclose([v["delta_R"], *v["fixed_ci95"], *v["refit_ci95"]],
                                       [0.5804363505228993, 0.4180472233719909, 0.7134304426830129,
                                        0.1988771530137249, 0.7080664118475217], rtol=0, atol=1e-12)
            print("Quotient-score tertile rates, delta R and both intervals match.")


if __name__ == "__main__":
    main()
