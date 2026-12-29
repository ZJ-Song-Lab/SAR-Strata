"""Reproduce matched-box recall stratification on the fixed DSSDD orbit split.

See ORBIT_BOX.md for the offline training, evaluation and prediction replay steps.
"""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SEED = 20261229
SPLITS = {"train": "train", "val": "internal_val", "test": "holdout"}


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo") and len(args) > 1:
        dest = args[1][0] if event == "socket.connect" and isinstance(args[1], tuple) else args[0]
        if str(dest) not in ("127.0.0.1", "::1", "localhost"):
            raise OSError("Offline local experiment")


# Child data-loader processes inherit the offline configuration.
if __name__ in ("__main__", "__mp_main__"):
    sys.addaudithook(offline)
    os.environ.update(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="2",
                      NUMEXPR_NUM_THREADS="1")

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(name, data):
    path = OUT / (name+".json")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read(name):
    return json.loads((OUT/(name+".json")).read_text(encoding="utf-8"))


def stem(k):
    return k.replace("/", "_")


def setup():
    os.environ.update(YOLO_OFFLINE="true", YOLO_CONFIG_DIR=str(CONFIG), YOLO_AUTOINSTALL="false",
                      WANDB_MODE="disabled", COMET_MODE="DISABLED", PYTHONIOENCODING="utf-8",
                      MPLCONFIGDIR=str(OUT/"mpl"))
    for p in (OUT, CONFIG, OUT/"mpl", OUT/"runs"):
        p.mkdir(parents=True, exist_ok=True)
    os.chdir(OUT)
    arial = Path(os.environ.get("WINDIR", "")) / "Fonts" / "arial.ttf"
    if arial.is_file() and not (CONFIG/"Arial.ttf").exists():
        shutil.copyfile(arial, CONFIG/"Arial.ttf")
    import torch
    import ultralytics
    from ultralytics.utils import SETTINGS
    SETTINGS.update({k: False for k in ("sync", "tensorboard", "wandb", "mlflow", "clearml",
        "comet", "dvc", "hub", "neptune", "raytune", "wb") if k in SETTINGS})
    if DEVICE != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device is required unless --device cpu is selected")
        torch.cuda.set_per_process_memory_fraction(0.84, 0)
    torch.set_num_threads(2)
    return dict(device="cpu" if DEVICE=="cpu" else torch.cuda.get_device_name(0), torch=str(torch.__version__),
                cuda=torch.version.cuda, ultralytics=str(ultralytics.__version__), numpy=np.__version__)


def export(data):
    import cv2
    cv2.setNumThreads(1)
    raw = OUT/"data"
    train_keys = data.tiles["train"]
    # Estimate display limits only from fitting tiles and reuse them for every role.
    values = np.concatenate([data.image(k)[:, ::4, ::4].reshape(-1) for k in train_keys[::4]])
    lo, hi = np.percentile(values, [0.2, 99.8]).tolist()
    norm = dict(lo_db=lo, hi_db=hi, rgb="C22 dB, C11 dB, arithmetic mean of dB channels",
                fit="Percentiles 0.2 and 99.8 pooled over both channels, train[::4], pixels [::4,::4]",
                n_fit_tiles=len(train_keys[::4]), n_values=values.size)
    keys = {sp:data.tiles[role] for sp, role in SPLITS.items()}
    allkeys = sum(keys.values(), [])
    assert len(set(allkeys)) == len(allkeys) == 1006
    assert not set(data.tiles["cal"]).intersection(allkeys)
    assert [len(x) for x in keys.values()] == [592,120,294]
    assert [sum(len(data.boxes[k]) for k in v) for v in keys.values()] == [1609,365,704]
    assert len(set(data.groups[k] for k in allkeys)) == 32
    hashes = {}
    for sp, ids in keys.items():
        images, labels = raw/"images"/sp, raw/"labels"/sp
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for k in ids:
            a, b = data.image(k)
            rgb = np.stack([a, b, .5*(a+b)], axis=-1)
            rgb = np.clip((rgb-lo)/(hi-lo), 0, 1)
            bgr = (rgb[:,:,::-1]*255.+.5).astype(np.uint8)
            img = images/(stem(k)+".png")
            if not cv2.imwrite(str(img), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
                raise IOError(img)
            txt = labels/(stem(k)+".txt")
            lines = []
            for x, y, w, h in data.boxes[k]:
                cx, cy, bw, bh = np.clip([(x+w/2)/256, (y+h/2)/256, w/256, h/256], 0, 1)
                assert bw > 0 and bh > 0
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n")
            txt.write_text("".join(lines), encoding="utf-8")
            hashes[k] = [digest(img), digest(txt)]
        if set(p.stem for p in images.glob("*.png")) != set(map(stem, ids)):
            raise ValueError("Unexpected image in "+sp)
        print(sp, len(ids), "images", flush=True)
    save("export", dict(keys=keys, png_label_sha256=hashes, norm=norm))
    # Training configuration does not provide a test path.
    (OUT/"data.yaml").write_text(f"path: {json.dumps(raw.as_posix())}\ntrain: images/train\n"
        "val: images/val\nnames:\n  0: ship\n", encoding="utf-8")
    return norm


def train(data, engine, env):
    import torch
    from ultralytics import YOLO
    if (OUT/"protocol.json").exists():
        raise FileExistsError("A fit has already been started in this directory")
    norm = export(data)
    sources = [engine/p for p in ("corpus.py", "orbit_roles.json", "stratify.py")]
    sources.append(Path(__file__).resolve())
    sources.extend([OUT/"export.json", OUT/"data.yaml"])
    save("protocol", dict(utc=datetime.now(timezone.utc).isoformat(), env=env,
        purpose="Exploratory matched-box endpoint on the same grouped internal replication",
        seed=SEED, architecture=MODEL+".yaml, random initialization", epochs=60,
        batch=16, resolution=256, workers=WORKERS, amp=False, deterministic=True, pretrained=False,
        split=SPLITS, counts=data.counts, orbits=data.orbits, normalization=norm,
        excluded="The 181 calibration tiles are unused in the detector. 49 unmapped tiles excluded.",
        selection="Ultralytics best.pt by internal validation fitness. Maximum validation F1 at IoU 0.50, highest confidence resolves ties. Accept confidence >= cutoff.",
        predictions="conf=0.001, max_det=100. Single-class AP over 101 recall points; confidence-first greedy best free IoU matched, tied scores grouped.",
        postprocess="NMS IoU=0.70" if MODEL=="yolo11n" else "End-to-end one-to-one predictions without IoU NMS",
        statistics="Recall50 range by ship-window and tile-background CV^2 tertiles. Resample 12 holdout orbits with replacement, 1000 paired replicates, seed 20261226. Conditional on fitted weights and cutoff.",
        sha256={p.name:digest(p) for p in sources}))
    print("TRAIN START", time.ctime(), env, norm, flush=True)
    model = YOLO(MODEL+".yaml")
    model.train(data=str(OUT/"data.yaml"), epochs=60, imgsz=256, batch=16, seed=SEED,
                deterministic=True, pretrained=False, workers=WORKERS, project=str(RUN.parent),
                name=RUN.name, exist_ok=True, plots=False, verbose=False, amp=False, device=DEVICE)
    with (RUN/"results.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    assert len(records)==60 and BEST.exists()
    save("training", dict(epochs=len(records), best_sha256=digest(BEST),
        args_sha256=digest(RUN/"args.yaml"), results_sha256=digest(RUN/"results.csv"),
        training_script_sha256=digest(Path(__file__)), peak_reserved_mib=None if DEVICE=="cpu" else torch.cuda.max_memory_reserved()/2**20))


# Single-class, confidence-ordered matching on each image. AP groups tied scores.
IOU = np.arange(50, 96, 5, dtype=np.float32) / 100


def xywh_to_xyxy(b):
    x, y, w, h = b[:4]
    return [float(x), float(y), float(x + w), float(y + h)]


def iou_matrix(preds, gts):
    """preds (N,4) xyxy, gts (M,4) xyxy -> (N,M) IoU."""
    if len(preds) == 0 or len(gts) == 0:
        return np.zeros((len(preds), len(gts)), np.float32)
    p = np.asarray(preds, np.float32)[:, None, :]
    g = np.asarray(gts, np.float32)[None, :, :]
    xa = np.maximum(p[:, :, 0], g[:, :, 0]); ya = np.maximum(p[:, :, 1], g[:, :, 1])
    xb = np.minimum(p[:, :, 2], g[:, :, 2]); yb = np.minimum(p[:, :, 3], g[:, :, 3])
    iw = np.maximum(0.0, xb - xa); ih = np.maximum(0.0, yb - ya)
    inter = iw * ih
    ap = np.maximum(0.0, p[:, :, 2] - p[:, :, 0]) * np.maximum(0.0, p[:, :, 3] - p[:, :, 1])
    ag = np.maximum(0.0, g[:, :, 2] - g[:, :, 0]) * np.maximum(0.0, g[:, :, 3] - g[:, :, 1])
    return (inter / np.maximum(ap + ag - inter, 1e-12)).astype(np.float32)


def ci(a):
    return np.percentile(a, [2.5, 97.5]).tolist()


def box_metrics(preds, gt, keys, tune=False, threshold=None, boot=None):
    # Descending confidence, deterministic geometry tie break, highest free IoU.
    scores, tps, image_ids, matched = [], [], [], {}
    totals = np.asarray([len(gt.get(k, [])) for k in keys])
    n_gt = int(totals.sum())
    if n_gt == 0:
        raise ValueError("No annotated boxes")
    for i, key in enumerate(keys):
        boxes = sorted(preds[key], key=lambda b: (-b[4], *b[:4]))[:100]
        g = [xywh_to_xyxy(b) for b in gt.get(key, [])]
        conf = np.asarray([b[4] for b in boxes], np.float64)
        if not np.isfinite(conf).all():
            raise ValueError(f"Bad confidence in {key}")
        ov = iou_matrix([b[:4] for b in boxes], g)
        assigned = np.zeros((len(IOU), len(g)), bool)
        ok = np.zeros((len(boxes), len(IOU)), bool)
        matched[key] = [None] * len(g)
        if len(g):
            for j in np.flatnonzero(ov.max(axis=1) >= 0.5):
                available = np.where(assigned, -1, ov[j])
                best = available.argmax(axis=1)
                valid = np.flatnonzero(available[np.arange(len(IOU)), best] >= IOU)
                ok[j, valid] = True
                assigned[valid, best[valid]] = True
                if ok[j, 0]:
                    matched[key][best[0]] = float(conf[j])
        scores.append(conf)
        tps.append(ok)
        image_ids.append(np.full(len(boxes), i))
    scores, tp, ids = map(np.concatenate, (scores, tps, image_ids))
    order = np.argsort(-scores, kind="stable")
    scores, tp, ids = scores[order], tp[order], ids[order]
    ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) if scores.size else np.array([], int)
    ctp = np.cumsum(tp, axis=0, dtype=np.int64)[ends]
    prec = ctp / (ends[:, None] + 1)
    env = np.maximum.accumulate(prec[::-1], axis=0)[::-1]
    ap = []
    for j in range(len(IOU)):
        ix = np.searchsorted(ctp[:, j] * 100, np.arange(101) * n_gt)
        ap.append(float(np.r_[env[:, j], 0.0][ix].mean()))
    r = dict(mAP50=ap[0], mAP75=ap[5], mAP50_95=float(np.mean(ap)),
             n_gt=n_gt, n_pred=len(scores), AP_by_iou=ap)
    if tune:
        f1 = 2 * ctp[:, 0] / (n_gt + ends + 1)
        threshold = float(scores[ends[f1.argmax()]]) if len(f1) and f1.max() > 0 else 1.000001
    if threshold is not None:
        use = scores >= threshold
        n, hits = int(use.sum()), int(tp[use, 0].sum())
        r.update(threshold=threshold, TP=hits, FP=n-hits, FN=n_gt-hits,
                 precision50=hits/max(1, n), recall50=hits/n_gt, F1_50=2*hits/(n_gt+n))
        if boot is not None:
            by_img = np.bincount(ids[use & tp[:, 0]], minlength=len(keys))
            r["recall50_ci95"] = ci((boot @ by_img) / (boot @ totals))
    return r, matched


def predict(keys, split, verify):
    name = "predictions_" + split
    end_to_end = MODEL == "yolo26n"
    if verify:
        report = read(name)
        assert report["sha256"] == digest(BEST) and report["end_to_end"] == end_to_end
        assert report["model"] == MODEL and report["seed"] == SEED
        assert set(report["predictions"]) == set(keys)
        return report["predictions"]
    from ultralytics import YOLO
    import torch
    net = YOLO(str(BEST))
    reverse = {stem(k):k for k in keys}
    out = {}
    # In Ultralytics 8.4.189 an explicit nms=False selects the one-to-one head.
    # The default nms=None instead selects the one-to-many branch even on YOLO26n.
    head = {"nms": False} if end_to_end else {}
    for r in net.predict(source=str(OUT/"data"/"images"/split), stream=True, imgsz=256, batch=16,
                         device=DEVICE, conf=.001, iou=.7, max_det=100, save=False, verbose=False,
                         project=str(OUT/"runs"), name="pred", exist_ok=True, **head):
        k = reverse[Path(r.path).stem]
        assert k not in out
        out[k] = [] if r.boxes is None else torch.cat((r.boxes.xyxy,r.boxes.conf[:,None]),1).cpu().tolist()
    actual = bool(getattr(net.predictor.model, "end2end", False))
    assert actual == end_to_end and set(out) == set(keys)
    save(name, dict(model=MODEL, seed=SEED, sha256=digest(BEST), end_to_end=actual,
                    NMS_iou=None if actual else .7, raw_format="xyxy confidence", predictions=out))
    return out


def get_rows(data, matched, cutoff):
    import stratify as st
    from collections import defaultdict
    logs, counts = defaultdict(list), defaultdict(int)
    for (_, key, _, _), a in zip(data.h0["holdout"], data.background("holdout"), strict=True):
        logs[key].append(st.window_log_cv(st.power(a)))
    bg = {k: np.expm1(np.median(logs[k])) if logs[k] else st.fallback(st.power(data.image(k)), data.boxes[k])
          for k in data.tiles["holdout"]}
    rows = []
    for k, box, a in data.ships():
        j = counts[k]
        s = matched[k][j]
        rows.append(dict(model=MODEL, seed=SEED, key=k, box_idx=j, cluster=data.groups[k],
                         x=box[0], y=box[1], width=box[2], height=box[3],
                         hit=int(s is not None and s>=cutoff), score=s, threshold=cutoff,
                         C_ship=np.expm1(st.window_log_cv(st.power(a))), C_bg=bg[k], sea_n=len(logs[k])))
        counts[k] += 1
    return rows


def analyze(rows):
    import stratify as st
    groups = st.indices(np.asarray([r["cluster"] for r in rows]))
    h = np.asarray([r["hit"] for r in rows])[:,None]
    variables = [np.asarray([r[k] for r in rows]) for k in ("C_ship","C_bg")]
    assert len(groups) == 12 and len(h)==704
    rng = np.random.default_rng(20261226)
    ix = [st.sample(groups, rng) for _ in range(1000)]
    out = dict(n=len(h), clusters=len(groups), replicates=len(ix), seed=20261226,
               recall50=float(h.mean()), recall50_ci95=st.interval([h[i].mean() for i in ix]))
    boot = []
    for name, v in zip(("ship","bg"), variables):
        labels, edges, n, hits, p = st.rates(v,h)
        for r, label in zip(rows,labels):
            r[name+"_tertile"] = int(label)+1
        samples = np.array([st.rates(v[i],h[i])[-1][:,0] for i in ix])
        boot.append(np.ptp(samples, axis=1))
        out[name] = dict(edges=edges.tolist(), n=n.tolist(), hits=hits[:,0].tolist(),
                         rates=p[:,0].tolist(), rates_ci95=st.interval(samples),
                         R=float(np.ptp(p)), R_ci95=st.interval(boot[-1]))
    diff = boot[0]-boot[1]
    out.update(delta_R=out["ship"]["R"]-out["bg"]["R"], delta_R_ci95=st.interval(diff),
               finite_replicates=int(np.isfinite(diff).sum()))
    return out


def evaluate(data, engine, verify):
    tr, config = read("training"), read("protocol")
    assert tr["best_sha256"] == digest(BEST) and tr["epochs"] == 60
    assert config["seed"] == SEED and config["architecture"].startswith(MODEL+".yaml,")
    assert tr["args_sha256"] == digest(RUN/"args.yaml")
    assert tr["results_sha256"] == digest(RUN/"results.csv")
    for f,h in config["sha256"].items():
        root = OUT if f in ("export.json","data.yaml") else engine
        path = Path(__file__).resolve() if f == "orbit_box.py" else root / f
        if digest(path) != h:
            raise ValueError(f"Source or input changed since training: {f}")
    export_meta = read("export")
    for sp, role in SPLITS.items():
        assert data.tiles[role] == export_meta["keys"][sp]
        for key in data.tiles[role]:
            image = OUT/"data"/"images"/sp/(stem(key)+".png")
            label = OUT/"data"/"labels"/sp/(stem(key)+".txt")
            if [digest(image), digest(label)] != export_meta["png_label_sha256"][key]:
                raise ValueError(f"Export changed for {key}")
    vk, tk = data.tiles["internal_val"], data.tiles["holdout"]
    vp = predict(vk,"val",verify)
    validation, _ = box_metrics(vp, data.boxes, vk, tune=True)
    if verify:
        assert validation == read("validation")
    else:
        save("validation",validation)
    test_predictions = predict(tk,"test",verify)
    test, matched = box_metrics(test_predictions, data.boxes, tk, threshold=validation["threshold"])
    rows = get_rows(data, matched, validation["threshold"])
    result = analyze(rows)
    assert result["recall50"]==test["recall50"] and sum(r["hit"] for r in rows)==test["TP"]
    report = dict(model=MODEL, seed=SEED, validation=validation, test=test, paired=result,
                  checkpoint_sha256=digest(BEST), postprocess=read("predictions_test")["NMS_iou"])
    if verify:
        assert report == read("metrics")
        with (OUT/"hits.csv").open(encoding="utf-8", newline="") as f:
            assert list(csv.DictReader(f)) == [{k: "" if v is None else str(v) for k,v in r.items()} for r in rows]
    else:
        with (OUT/"hits.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        save("metrics",report)
    print(json.dumps(report, indent=2, allow_nan=False))


def main():
    global OUT, CONFIG, MODEL, RUN, BEST, DEVICE, WORKERS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "evaluate", "verify", "check"])
    parser.add_argument("--data", type=Path, required=True, help="Original DSSDD distribution")
    parser.add_argument("--out", type=Path, required=True, help="Separate directory for each detector")
    parser.add_argument("--model", choices=["yolo11n", "yolo26n"], required=True)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--workers", type=int, default=4, help="Training data-loader workers")
    parser.add_argument("--engine", type=Path, default=HERE, help="Directory with corpus.py and stratify.py")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to retain input and output checks")
    root, engine = args.data.resolve(), args.engine.resolve()
    OUT, MODEL = args.out.resolve(), args.model
    CONFIG = OUT / "config"
    RUN = OUT / "runs" / MODEL
    BEST = RUN / "weights" / "best.pt"
    DEVICE = "cpu" if args.device == "cpu" else 0
    WORKERS = args.workers
    if args.action in ("train", "check"):
        if OUT.exists() and (not OUT.is_dir() or any(OUT.iterdir())):
            raise FileExistsError("Training and export checks require new or empty output directories")
        OUT.mkdir(parents=True, exist_ok=True)
    elif not (OUT/"training.json").is_file():
        raise FileNotFoundError("Expected a completed training run under --out")
    if args.action == "evaluate" and (OUT/"metrics.json").exists():
        raise FileExistsError("Evaluation already complete. Use verify to replay saved predictions.")
    sys.path.insert(0, str(engine))
    from corpus import Corpus
    env = setup() if args.action in ("train", "evaluate") else {}
    data = Corpus(root, workers=3)
    if args.action == "check":
        print(json.dumps(export(data), indent=2))
    elif args.action == "train":
        train(data, engine, env)
    else:
        evaluate(data, engine, args.action == "verify")


if __name__ == "__main__":
    main()
