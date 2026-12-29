"""Fit and evaluate the orbit-separated DSSDD window scorer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random

import numpy as np
from scipy.ndimage import median_filter, uniform_filter
from scipy.special import digamma, polygamma
import torch
from torch import nn

from corpus import Corpus, N, SEED

BATCH, MAX_EPOCHS, ALPHA = 64, 200, .01
BIAS = float(digamma(4.) - np.log(4.))
STDEV = float(np.sqrt(polygamma(1, 4.)))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def power(db):
    return np.power(10., db.astype(np.float64) / 10.).mean(axis=0)


def log_input(z):
    z = np.maximum(z, 1e-12)
    upper = np.log(np.maximum(median_filter(z, size=11), 1e-12)) + 2 * STDEV
    return (np.minimum(np.log(z), upper) - BIAS).astype(np.float32)[None]


def training_pair(db):
    x = log_input(power(db))
    f = np.fft.fftfreq(N)
    disk = (f[:, None]**2 + f[None, :]**2) <= .05**2
    target = np.fft.ifft2(np.fft.fft2(x[0]) * disk).real.astype(np.float32)
    return x, target[None]


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.b = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout),
                               nn.GELU(), nn.Conv2d(cout, cout, 3, padding=1),
                               nn.GroupNorm(8, cout), nn.GELU())

    def forward(self, x):
        return self.b(x)


class DeltaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = Block(1, 32)
        self.down = nn.Conv2d(32, 32, 3, stride=2, padding=1)
        self.mid = Block(32, 64)
        self.up = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.out = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        h = self.inp(x)
        u = self.up(self.mid(self.down(h)))
        return self.out(torch.cat([u, h], dim=1))


def audit(errors):
    """Every 20 epochs, check the 90th percentile of centered validation gains."""
    e = np.stack(errors)
    gains = e[0][None, :] - e
    centered = gains - gains.mean(axis=1, keepdims=True)
    q = np.quantile(centered, .9, axis=1)
    rank = np.argsort(np.argsort(q))
    rho = 0. if q.std() < 1e-12 else float(np.corrcoef(np.arange(len(q)), rank)[0, 1])
    half = len(q) // 2
    jump = float(q[-half:].mean() - q[:half].mean())
    noise = float(centered[-1].std())
    return {"spearman_q90":rho, "jump":jump, "noise":noise, "pass":rho < .5 and jump < 2*noise}


def train(data, pool, device, out, training_seed=SEED, exclude_padded_fit=False):
    # The split, candidate order and one-per-tile calibration draw have private,
    # fixed RNGs. Only initialization and shuffled minibatches use this seed.
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(training_seed)
    removed = []

    def windows(role):
        for row, db in zip(data.h0[role], data.background(role), strict=True):
            if role == "train" and exclude_padded_fit and np.all(db == -60):
                removed.append(row[0])
                continue
            yield db

    def tensors(role):
        x, t = zip(*pool.map(training_pair, windows(role)))
        return np.stack(x), np.stack(t)

    x, t = tensors("train")
    if len(removed) != (24 if exclude_padded_fit else 0):
        raise ValueError("Unexpected number of all-floor training windows")
    fit = dict(training_seed=training_seed, exclude_padded_fit=exclude_padded_fit,
               training_windows=len(x), removed_training_files=removed)
    mu, sd = float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64))
    xv, tv = tensors("internal_val")
    x, t, xv, tv = [torch.from_numpy(a).to(device) for a in ((x-mu)/sd, t, (xv-mu)/sd, tv)]
    model = DeltaNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, errors, history = float("inf"), [], []
    path = out / "best.pt"
    for epoch in range(MAX_EPOCHS):
        model.train()
        total = torch.zeros((), device=device)
        for ix in torch.randperm(len(x), device=device).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[ix]), t[ix])
            loss.backward()
            opt.step()
            total += loss.detach() * len(ix)
        model.eval()
        with torch.no_grad():
            error = torch.cat([(model(b)-target).square().mean(dim=(1,2,3))
                               for b, target in zip(xv.split(BATCH), tv.split(BATCH))])
        errors.append(error.cpu().numpy().astype(np.float64))
        mse = float(errors[-1].mean())
        check = audit(errors) if (epoch + 1) % 20 == 0 else None
        entry = dict(epoch=epoch, train=float(total)/len(x), val=mse, audit=check)
        history.append(entry)
        if not np.isfinite([mse, entry["train"]]).all():
            raise FloatingPointError("Nonfinite loss")
        if mse < best:
            best = mse
            torch.save(dict(state_dict=model.state_dict(), mu=mu, sd=sd, epoch=epoch, fit=fit), path)
        if epoch == 0 or (epoch+1) % 10 == 0:
            print(entry, flush=True)
        if check and not check["pass"]:
            break
    save(out / "training.json", dict(history=history, best_mse=best, fit=fit))
    return path


def local_score(u):
    # Includes the center cell. The original numerical floors are intentional.
    mean = np.maximum(uniform_filter(u, size=39, mode="reflect"), 1e-9)
    return (u / np.maximum(mean-1e-9, 1e-12)).max()


def score(windows, model, mu, sd, device, pool):
    def prepare(arr):
        z = power(arr)
        return z.astype(np.float32), (log_input(z) - mu) / sd

    def maxima(pair):
        z, lt = (v.astype(np.float64) for v in pair)
        return local_score(z), local_score(z / np.exp(lt))

    z, x = zip(*pool.map(prepare, windows))
    x = torch.from_numpy(np.stack(x)).to(device)
    with torch.no_grad():
        lt = torch.cat([model(b)[:, 0] for b in x.split(BATCH)]).cpu().numpy()
    values = np.asarray(list(pool.map(maxima, zip(z, lt))), dtype=np.float32)
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite score")
    return values


def threshold(c):
    k = math.ceil((1-ALPHA) * (len(c)+1))
    if k > len(c):
        raise ValueError("Insufficient calibration data")
    return k, float(np.sort(c)[k-1])


def evaluate(data, pool, device, checkpoint, out):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = DeltaNet()
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()

    def predict(windows):
        return score(windows, model, ck["mu"], ck["sd"], device, pool)

    cal = predict(data.background("cal"))
    cal_keys = np.asarray([row[1] for row in data.h0["cal"]])
    rng = random.Random(SEED+1)
    choices = [rng.choice(np.flatnonzero(cal_keys == k).tolist()) for k in sorted(set(cal_keys))]
    rules = {}
    for name, v in (("all_cal_windows", cal), ("one_per_cal_tile", cal[choices])):
        rules[name] = [threshold(col) for col in v.T]
    te = predict(data.background("holdout"))
    ship_keys, ship_boxes, windows = zip(*data.ships())
    ship = predict(windows)
    result = {}
    for name, pair in rules.items():
        result[name] = {}
        for j, (method, (k, tau)) in enumerate(zip(("S_a", "S_b"), pair)):
            hit, fp = ship[:, j] > tau, te[:, j] > tau
            result[name][method] = dict(tau=tau, k=k, alpha=ALPHA, hits=int(hit.sum()),
                                       n_ship=len(ship), pd=float(hit.mean()), n_te=len(te),
                                       false_alarms=int(fp.sum()), pfa=float(fp.mean()),
                                       n_cal=len(cal) if name == "all_cal_windows" else len(choices))
    scores = np.concatenate((cal, te, ship))
    arrays = dict(S_a=scores[:,0], S_b=scores[:,1],
                  role=np.repeat(["cal", "te", "ship"], [len(cal), len(te), len(ship)]),
                  ship_keys=np.asarray(ship_keys), ship_bboxes=np.asarray(ship_boxes, np.float64),
                  tau=result["all_cal_windows"]["S_b"]["tau"], alpha=ALPHA,
                  one_per_cal_tile_idx=np.asarray(choices))
    for name, source in (("cal", "cal"), ("te", "holdout")):
        arrays[name+"_keys"] = np.asarray([r[1] for r in data.h0[source]])
        arrays[name+"_files"] = np.asarray([r[0] for r in data.h0[source]])
    for name in ("cal", "te", "ship"):
        arrays[name+"_parents"] = np.asarray([data.groups[k] for k in arrays[name+"_keys"]])
    np.savez_compressed(out / "orbit_scores.npz", **arrays)
    summary = dict(counts=data.counts, metrics=result, device=device, seed=SEED, fit=ck.get("fit"),
                   best_epoch=int(ck["epoch"]), mu=ck["mu"], sd=ck["sd"])
    save(out / "orbit_summary.json", summary)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="DSSDD root with originalTIF and annotations")
    parser.add_argument("--out", type=Path, required=True, help="New output directory for this run")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--training-seed", type=int, metavar="INT",
                        help=f"Seed for initialization and minibatches only (default {SEED})")
    parser.add_argument("--exclude-padded-fit", action="store_true",
                        help="Exclude all-floor windows from training and its normalization only")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Verify the split and background identities only")
    mode.add_argument("--fit", action="store_true", help="Fit from scratch, select a checkpoint and evaluate")
    mode.add_argument("--checkpoint", type=Path, help="Evaluate a previously fitted DeltaNet")
    args = parser.parse_args()
    if not args.fit and (args.training_seed is not None or args.exclude_padded_fit):
        parser.error("--training-seed and --exclude-padded-fit apply only to --fit")
    if args.training_seed is None:
        args.training_seed = SEED
    if not 0 <= args.training_seed < 2**32:
        parser.error("--training-seed must be in [0, 2**32)")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("--out must be empty or new")
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.workers)
    torch.set_num_interop_threads(1)
    dataset = Corpus(args.data, args.workers)
    print(dataset.counts, flush=True)
    save(args.out / "orbit_split.json", dataset.split)
    if args.check:
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    with ThreadPoolExecutor(args.workers) as pool:
        checkpoint = args.checkpoint
        if args.fit:
            checkpoint = train(dataset, pool, args.device, args.out, args.training_seed,
                               args.exclude_padded_fit)
        evaluate(dataset, pool, args.device, checkpoint, args.out)


if __name__ == "__main__":
    main()
