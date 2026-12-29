"""Rebuild the orbit-separated DSSDD windows directly from TIFF and XML."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree
import hashlib
import json
import random
import re

import numpy as np
import tifffile

ROLES = ("train", "internal_val", "cal", "holdout")
SEED = 20261229
SAMPLE_SEED = 20261223
N = 64
PRODUCT = re.compile(r"(S1[A-Z])_IW_SLC__1S[A-Z]{2}_\d{8}T\d{6}_\d{8}T\d{6}_(\d{6})_[A-F0-9]{6}_[A-F0-9]{4}(?![A-F0-9])")


def digest(ids):
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def tile_db(path):
    """Return the two diagonal covariance channels in float32 dB."""
    raw = tifffile.imread(path, maxworkers=1)
    if raw.shape != (256, 256, 4):
        raise ValueError(f"Unexpected covariance shape for {path.name}")
    power = raw[:, :, (3, 0)].astype(np.float64).transpose(2, 0, 1)
    if not np.isfinite(power).all():
        raise ValueError(f"Nonfinite input in {path.name}")
    return np.ascontiguousarray(10 * np.log10(np.maximum(power, 1e-6)), dtype=np.float32)


def metadata(root, key):
    identifiers = set()
    boxes = []
    for source in ("HorizontalBox", "RotatableBox"):
        tree = ElementTree.parse(root / "annotations" / source / (key + ".xml"))
        identifiers.update(PRODUCT.findall(" ".join(tree.getroot().itertext()).upper()))
        if source == "HorizontalBox":
            for node in tree.iter("bndbox"):
                x, y, right, bottom = [float(node.findtext(k)) for k in ("xmin","ymin","xmax","ymax")]
                boxes.append([x, y, right-x, bottom-y])
    if len(identifiers) > 1:
        raise ValueError(f"Conflicting orbit metadata in {key}")
    return ("_".join(next(iter(identifiers))) if identifiers else None), boxes


def candidates(db, boxes):
    """Return eligible background crop origins in row-major order."""
    keep = []
    for y in range(0, 193, 32):
        for x in range(0, 193, 32):
            if any(not (x+N <= gx-16 or gx+w+16 <= x or y+N <= gy-16 or gy+h+16 <= y)
                   for gx, gy, w, h in boxes):
                continue
            p = np.power(10., db[0, y:y+N, x:x+N].astype(np.float64) / 10.)
            med = np.median(p)
            if med > 0 and np.percentile(p, 99) / med < 15:
                keep.append((x, y))
    return keep


def padding(db):
    # Summed-area counts for every integer 64 x 64 origin, independent of sampling.
    floor = (db == -60).all(axis=0)
    if floor.sum() < N*N:
        return False
    c = np.pad(floor, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return bool(np.any(c[N:, N:] + c[:-N, :-N] - c[N:, :-N] - c[:-N, N:] == N*N))


def partition(groups, forced):
    """Exact post-hoc split rule. No H0 scores or ship labels enter the objective."""
    size = Counter(groups.values())
    rng = random.Random(SEED)
    targets = (.50, .10, .15, .25)
    if len(size) != 40 or len(groups) != 1187:
        raise ValueError("Expected 1,187 mapped tiles spanning 40 orbits")
    best = float("inf")
    for _ in range(10000):
        perm = sorted(set(size) - forced)
        rng.shuffle(perm)
        perm = sorted(forced) + perm
        pieces = [perm[:16], perm[16:20], perm[20:28], perm[28:]]
        cost = sum((sum(size[g] for g in piece) / len(groups) - t)**2
                   for piece, t in zip(pieces, targets))
        if cost < best:
            best, chosen = cost, pieces
    orbits = {r: sorted(p) for r, p in zip(ROLES, chosen)}
    tiles = {r: sorted(k for k, g in groups.items() if g in orbits[r]) for r in ROLES}
    return orbits, tiles


class Corpus:
    def __init__(self, root, workers):
        ref = json.loads(Path(__file__).with_name("orbit_roles.json").read_text(encoding="utf-8"))
        # Even excluded tiles consume random draws in the original sampling pass.
        paths = [p for split in ("train", "test")
                 for p in sorted((root / "originalTIF" / split).glob("*.tif"))]
        self.files = {p.parent.name + "/" + p.stem: p for p in paths}
        if len(self.files) != 1236:
            raise ValueError("Expected 856 train and 380 test TIFFs under originalTIF")
        self.groups, self.boxes = {}, {}
        forced, excluded, records = set(), [], []
        rng = random.Random(SAMPLE_SEED)

        def scan(k):
            g, b = metadata(root, k)
            a = tile_db(self.files[k])
            return g, b, padding(a), candidates(a, b)

        with ThreadPoolExecutor(workers) as pool:
            for k, (g, b, pad, eligible) in zip(self.files, pool.map(scan, self.files)):
                self.boxes[k] = b
                if g is None:
                    excluded.append(k)
                else:
                    self.groups[k] = g
                    if pad:
                        forced.add(g)
                rng.shuffle(eligible)
                for x, y in eligible[:6]:
                    name = f"dssdd_{k.replace('/', '_')}_{x}_{y}.npy"
                    records.append((name, k, x, y))
        self.orbits, self.tiles = partition(self.groups, forced)
        if (sorted(excluded) != sorted(ref["excluded"]) or self.tiles != ref["tiles"]
                or self.orbits != ref["orbits"]):
            raise ValueError("Orbit split differs from the reference membership")
        if digest([row[0] for row in records]) != ref["all_background_ids_sha256"]:
            raise ValueError("The regenerated background list differs from the reference")
        self.h0, self.counts = {}, {}
        for r, ids in self.tiles.items():
            keys = set(ids)
            win = self.h0[r] = sorted(row for row in records if row[1] in keys)
            if digest([row[0] for row in win]) != ref["background_ids_sha256"][r]:
                raise ValueError(f"Different background windows for {r}")
            self.counts[r] = dict(orbits=len(self.orbits[r]), tiles=len(ids),
                                  tiles_with_h0=len({row[1] for row in win}), windows=len(win),
                                  boxes=sum(len(self.boxes[k]) for k in ids))
        if self.counts["holdout"]["boxes"] != 704:
            raise ValueError("Expected 704 holdout annotations")
        self.split = dict(counts=self.counts, orbits=self.orbits, tiles=self.tiles, seed=SEED,
                          excluded=sorted(excluded), tile_to_orbit=self.groups,
                          h0_files={r:[row[0] for row in rows] for r, rows in self.h0.items()})

    @lru_cache(maxsize=2)
    def image(self, key):
        return tile_db(self.files[key])

    def crop(self, key, x, y):
        return np.ascontiguousarray(self.image(key)[:, y:y+N, x:x+N])

    def background(self, role):
        for _, k, x, y in self.h0[role]:
            yield self.crop(k, x, y)

    def ships(self):
        for key in self.tiles["holdout"]:
            for box in self.boxes[key]:
                left, top, w, h = box
                x = min(max(int(left+w/2)-N//2, 0), 256-N)
                y = min(max(int(top+h/2)-N//2, 0), 256-N)
                yield key, box, self.crop(key, x, y)
