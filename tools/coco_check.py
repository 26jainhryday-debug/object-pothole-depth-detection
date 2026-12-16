"""Checks object detection on the public COCO val2017 pictures, which were not
used to train YOLOv8. Needs the pictures and labels in YOLO format:

    python3 tools/coco_check.py <images folder> <labels folder> [--model yolov8n.pt]

These pictures are ordinary photographs, not views from the car, so the result
is a reference and does not replace a test on the car.
"""
import argparse
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "pi"))
from detector import GROUPS                                  # noqa: E402

LARGE = 96 * 96       # COCO's own limit for a "large" object, in pixels


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area


def read_labels(path, names, w, h):
    out = []
    if os.path.exists(path):
        for line in open(path):
            p = line.split()
            name = names[int(p[0])]
            if name in GROUPS:
                cx, cy, bw, bh = (float(v) for v in p[1:5])
                out.append((name, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                                   (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def match(found, truth):
    """Pairs each detection with at most one real object (IoU 0.5, same class).
    Returns the matched truth index, or None, for each detection."""
    used, pairs = set(), []
    for name, score, box in sorted(found, key=lambda f: -f[1]):
        best, at = 0.5, None
        for i, (tname, tbox) in enumerate(truth):
            if i not in used and tname == name:
                v = iou(box, tbox)
                if v >= best:
                    best, at = v, i
        if at is not None:
            used.add(at)
        pairs.append((name, box, at))
    return pairs


def size(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def darker(img, rng):
    """About a fifth of the light, with camera noise."""
    return np.clip(img * 0.2 + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("labels")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--dark", action="store_true")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.model)
    rng = np.random.default_rng(0)
    files = sorted(f for f in os.listdir(args.images) if f.endswith(".jpg"))
    total = defaultdict(lambda: np.zeros(3, int))     # TP, FP, FN
    ms = []
    for f in files:
        img = cv2.imread(os.path.join(args.images, f))
        if args.dark:
            img = darker(img, rng)
        r = model(img, imgsz=args.size, conf=args.conf, verbose=False)[0]
        ms.append(sum(r.speed.values()))
        found = [(r.names[int(c)], s, tuple(b)) for b, s, c in
                 zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())
                 if r.names[int(c)] in GROUPS]
        h, w = img.shape[:2]
        truth = read_labels(os.path.join(args.labels, f[:-4] + ".txt"), r.names, w, h)
        pairs = match(found, truth)
        hit = {at for _, _, at in pairs if at is not None}
        for name, box, at in pairs:
            # a box is counted as large by its object, or by itself if wrong
            big = size(truth[at][1] if at is not None else box) > LARGE
            for key in (GROUPS[name], "overall"):
                total[key, "all"][0 if at is not None else 1] += 1
                if big:
                    total[key, "large"][0 if at is not None else 1] += 1
        for i, (name, box) in enumerate(truth):
            if i not in hit:
                for key in (GROUPS[name], "overall"):
                    total[key, "all"][2] += 1
                    if size(box) > LARGE:
                        total[key, "large"][2] += 1
    print(f"{args.model} size {args.size} conf {args.conf} dark {args.dark}: "
          f"{len(files)} pictures, median {np.median(ms):.1f} ms each")
    print("group      | objects |    TP |    FP |    FN | precision | recall |   F1")
    for kind in ("all", "large"):
        print(f"-- {kind} objects")
        for g in ("vehicle", "pedestrian", "obstacle", "sign", "overall"):
            tp, fp, fn = total[g, kind]
            p, rc = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
            print(f"{g:10s} | {tp + fn:7d} | {tp:5d} | {fp:5d} | {fn:5d} | {p:9.3f} | "
                  f"{rc:6.3f} | {2 * p * rc / max(p + rc, 1e-9):.3f}")


if __name__ == "__main__":
    main()
