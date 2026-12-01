#!/usr/bin/env python3
"""Drone detector study on DUT Anti-UAV. Run with .venv/bin/python.

  study.py A                      noise: yolo11n, yolo26n, 640, 50 epochs, 3 seeds
  study.py B                      epochs: 11n, 26n, 26m at 100 and 200
  study.py C --epochs N           grid: {11,26} x {n,s,m} x {640,960,1280}
  study.py D --epochs N CFG...    confirm: CFG like yolo26s:960, 2 more seeds each
  study.py report                 table of all finished runs

Finished runs are skipped and interrupted runs resume, so rerunning a stage is safe.
Only one stage uses the GPU at a time; others wait. Results are on VALIDATION only.
"""
import argparse
import csv
import fcntl
import json
import os
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RECALL_TARGET = 0.80   # false alarms per image are reported at this recall
FPPI_BUDGET = 0.05     # recall by size is reported at this many false alarms per image
BINS = (("small", 0, 16), ("medium", 16, 32), ("large", 32, 1e9))  # long side, px at 640


def cfg(model, imgsz, epochs, seed=42):
    batch = 4 if model.endswith("m") and imgsz == 1280 else 8  # 26m at 1280 ran out of memory at 8
    return dict(model=model, imgsz=imgsz, epochs=epochs, seed=seed, batch=batch)


def stage_configs(a):
    if a.stage == "A":
        return [cfg(m, 640, 50, s) for s in (42, 43, 44) for m in ("yolo11n", "yolo26n")]
    if a.stage == "B":
        return [cfg(m, 640, e) for e in (100, 200) for m in ("yolo11n", "yolo26n", "yolo26m")]
    if not a.epochs:
        sys.exit(f"stage {a.stage} needs --epochs (choose it from the stage B results)")
    if a.stage == "C":
        return [cfg(f + s, z, a.epochs) for z in (640, 960, 1280) for s in "nsm" for f in ("yolo11", "yolo26")]
    if not a.configs:
        sys.exit("stage D needs configs, e.g. yolo26s:960")
    pairs = [c.split(":") for c in a.configs]
    return [cfg(m, int(z), a.epochs, s) for m, z in pairs for s in (43, 44)]


def run_name(c):
    return f"{c['model']}_{c['imgsz']}_e{c['epochs']}_s{c['seed']}"


def tee(cmd, log):
    """Run cmd, showing its output and appending it to log."""
    with open(log, "ab") as fh:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for chunk in iter(lambda: p.stdout.read1(4096), b""):
            sys.stdout.buffer.write(chunk)
            sys.stdout.flush()
            fh.write(chunk)
        return p.wait()


def train(c, out, smoke):
    run = out / run_name(c)
    if (run / "trained").exists():
        return run
    args = dict(c, model=c["model"] + ".pt", project=str(out), exist_ok=True)
    if smoke:
        args.update(epochs=2, fraction=0.02)
    last = run / "weights" / "last.pt"
    if last.exists():
        print(f"resuming {run.name}")
        args.update(model=str(last), resume=True)
    cmd = [str(ROOT / "train.sh"), run.name] + [f"{k}={v}" for k, v in args.items()]
    if tee(cmd, out / f"{run.name}.log"):
        sys.exit(f"training failed or was interrupted: {run.name} (see {out / (run.name + '.log')})")
    (run / "trained").touch()
    return run


def ground_truth(image):
    """Boxes (xyxy) and size at 640 for one validation image."""
    r = ET.parse(ROOT / "data/raw/val/xml" / f"{image.stem}.xml").getroot()
    scale = 640 / max(int(r.findtext("size/width")), int(r.findtext("size/height")))
    boxes = []
    for b in r.iter("bndbox"):
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            boxes.append(((x1, y1, x2, y2), max(x2 - x1, y2 - y1) * scale))
    return boxes


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def operating_points(predictions, truths):
    """predictions: per image [(conf, xyxy)]; truths: per image [(xyxy, size)].
    Greedy matching at IoU 0.5, highest confidence first."""
    dets = []  # (conf, matched size or None)
    for preds, gts in zip(predictions, truths):
        free = list(range(len(gts)))
        for conf, box in sorted(preds, reverse=True):
            best = max(free, key=lambda i: iou(box, gts[i][0]), default=None)
            if best is not None and iou(box, gts[best][0]) >= 0.5:
                free.remove(best)
                dets.append((conf, gts[best][1]))
            else:
                dets.append((conf, None))
    dets.sort(key=lambda d: -d[0])
    sizes = [s for gts in truths for _, s in gts]
    n_img, n_gt = len(truths), len(sizes)
    out = {}
    tp = fp = 0
    out["fppi_at_recall"] = None  # stays None if the target recall is never reached
    for conf, size in dets:
        tp, fp = tp + (size is not None), fp + (size is None)
        if tp >= RECALL_TARGET * n_gt:
            out["fppi_at_recall"] = round(fp / n_img, 4)
            break
    kept, fp = [], 0
    for conf, size in dets:
        if size is None:
            fp += 1
            if fp > FPPI_BUDGET * n_img:
                out["conf_at_fppi"] = round(conf, 3)
                break
        else:
            kept.append(size)
    for name, lo, hi in BINS:
        total = sum(lo <= s < hi for s in sizes)
        out[f"recall_{name}"] = round(sum(lo <= s < hi for s in kept) / total, 4) if total else None
    return out


def evaluate(c, run, smoke):
    from ultralytics import YOLO

    best = str(run / "weights" / "best.pt")
    m = YOLO(best).val(data=str(ROOT / "data.yaml"), split="val", imgsz=c["imgsz"], batch=c["batch"],
                       plots=False, verbose=False, project=str(run), name="val", exist_ok=True)
    images = sorted((ROOT / "data/dataset/images/val").glob("*.jpg"))
    if smoke:
        images = images[:100]
    model = YOLO(best)
    preds = []
    for i in range(0, len(images), 8):
        for r in model.predict([str(p) for p in images[i:i + 8]], imgsz=c["imgsz"], conf=0.001,
                               max_det=100, verbose=False):
            preds.append(list(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist())))
    rows = [{k.strip(): v for k, v in x.items()} for x in csv.DictReader(open(run / "results.csv"))]
    # "time" restarts from zero after a resume, so add up the segments.
    seconds, prev = 0.0, 0.0
    for x in rows:
        t = float(x["time"])
        seconds += t - prev if t >= prev else t
        prev = t
    result = dict(c, name=run.name,
                  map50_95=round(float(m.box.map), 4), map50=round(float(m.box.map50), 4),
                  precision=round(float(m.box.mp), 4), recall=round(float(m.box.mr), 4),
                  best_epoch=int(max(rows, key=lambda x: float(x["metrics/mAP50-95(B)"]))["epoch"]),
                  epochs_run=int(rows[-1]["epoch"]), train_hours=round(seconds / 3600, 2),
                  **operating_points(preds, [ground_truth(p) for p in images]))
    (run / "eval.json").write_text(json.dumps(result, indent=2) + "\n")


def report(out):
    results = [json.loads(p.read_text()) for p in sorted(out.glob("*/eval.json"))]
    if not results:
        sys.exit(f"no finished runs in {out}")
    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    groups = {}
    for r in results:
        groups.setdefault((r["model"], r["imgsz"], r["epochs"]), []).append(r)
    print(f"{'model':8} {'imgsz':>5} {'ep':>4} {'seeds':>5} {'mAP50-95':>13} {'small':>6} {'medium':>6} "
          f"{'large':>6} {'FP/img':>7} {'best':>5} {'hours':>6}")
    for (model, imgsz, ep), g in sorted(groups.items(), key=lambda kv: -statistics.mean(r["map50_95"] for r in kv[1])):
        def mean(k):
            v = [r[k] for r in g if r[k] is not None]
            return f"{statistics.mean(v):.3f}" if v else "-"
        sd = f"{statistics.stdev(r['map50_95'] for r in g):.3f}" if len(g) > 1 else "  -  "
        print(f"{model:8} {imgsz:5} {ep:4} {len(g):5} {mean('map50_95'):>6} ±{sd:>5} {mean('recall_small'):>6} "
              f"{mean('recall_medium'):>6} {mean('recall_large'):>6} {mean('fppi_at_recall'):>7} "
              f"{statistics.mean(r['best_epoch'] for r in g):5.0f} {statistics.mean(r['train_hours'] for r in g):6.2f}")
    print(f"\nsmall/medium/large: recall at {FPPI_BUDGET} false alarms per image. "
          f"FP/img: false alarms per image at {RECALL_TARGET:.0%} recall.\nFull table: {out / 'summary.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("A", "B", "C", "D", "report"))
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--smoke", action="store_true", help="tiny runs to test the script (separate folder)")
    a = ap.parse_intermixed_args()  # allows: D yolo26s:960 --epochs 100
    out = ROOT / "runs" / ("study-smoke" if a.smoke else "study")
    if a.stage == "report":
        return report(out)
    configs = stage_configs(a)
    out.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "runs" / "gpu.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"stage {a.stage}: waiting for another stage to finish...", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX)
        for i, c in enumerate(configs, 1):
            run = out / run_name(c)
            if (run / "eval.json").exists():
                print(f"[{a.stage} {i}/{len(configs)}] {run.name}: done, skipping")
                continue
            print(f"[{a.stage} {i}/{len(configs)}] {run.name}", flush=True)
            train(c, out, a.smoke)
            # Evaluate in a fresh process so GPU memory is released between runs.
            subprocess.run([sys.executable, "-c",
                            "import sys, json; sys.path.insert(0, sys.argv[1]); import study; from pathlib import Path; "
                            "study.evaluate(json.loads(sys.argv[2]), Path(sys.argv[3]), sys.argv[4] == '1')",
                            str(ROOT), json.dumps(c), str(run), str(int(a.smoke))], check=True)
    print(f"stage {a.stage} complete")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
