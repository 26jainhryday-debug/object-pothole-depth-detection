"""Runs the functional test cases that can be checked without the car.

    python3 tools/function_check.py <images folder> <labels folder>

Objects: COCO val2017 pictures. Potholes: simulated roads. Motors: the real
ESP32 program with simulated pins. A pass here does not replace the car test.
"""
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path[:0] = [os.path.join(ROOT, p) for p in ("pi", "tests", "tools")]
import simulate as sim                                        # noqa: E402
from coco_check import LARGE, darker, iou, read_labels, size  # noqa: E402
from condition_study import same, trial                       # noqa: E402
from detector import GROUPS, ObjectDetector                   # noqa: E402

images, labels = sys.argv[1:3]
LIMIT = 200
model = ObjectDetector("yolov8n.pt", 320, 0.4)
names = model.model.names
files = sorted(f for f in os.listdir(images) if f.endswith(".jpg"))


def truth_of(f):
    img = cv2.imread(os.path.join(images, f))
    h, w = img.shape[:2]
    return img, read_labels(os.path.join(labels, f[:-4] + ".txt"), names, w, h)


def found(img):
    return [(n, b) for n, s, b in model.boxes(img) if n in GROUPS]


def seen(target, boxes):
    return any(n == target[0] and iou(b, target[1]) >= 0.5 for n, b in boxes)


one_person, one_vehicle, several, empty = [], [], [], []
for f in files:
    img, t = truth_of(f)
    if not t:
        empty.append(f)
    elif all(size(b) > LARGE for _, b in t):
        kinds = [GROUPS[n] for n, _ in t]
        if kinds == ["pedestrian"]:
            one_person.append(f)
        elif kinds == ["vehicle"]:
            one_vehicle.append(f)
        elif 2 <= len(t) <= 4:
            several.append(f)
one_person, one_vehicle, several, empty = (
    x[:LIMIT] for x in (one_person, one_vehicle, several, empty))


def rate(fs, change=None, need=seen):
    rng, ok = np.random.default_rng(0), 0
    for f in fs:
        img, t = truth_of(f)
        if change:
            img = change(img, t, rng)
        boxes = found(img)
        ok += all(need(x, boxes) for x in t)
    return f"{ok} of {len(fs)}"


def cover(img, t, rng):
    """Grey board over the lower half of the person."""
    x1, y1, x2, y2 = (int(v) for v in t[0][1])
    img = img.copy()
    img[(y1 + y2) // 2:y2, x1:x2] = 128
    return img


def upper_seen(target, boxes):
    n, (x1, y1, x2, y2) = target
    half = (x1, y1, x2, (y1 + y2) / 2)
    return seen(target, boxes) or seen((n, half), boxes)


# TC1: full program on a video file
with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for i in range(20):
        g, _ = sim.render(i * 0.7, 3.0, hole=(0, 32), seed=i)
        w.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    w.release()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "pi", "main.py"), "--source",
                        path, "--no-motors", "--no-window"], capture_output=True, text=True)
print("TC1  program on a video file:", "pass" if "20 frames" in r.stdout else "FAIL")

# TC2: same picture padded to three shapes must give the same person box
img, t = truth_of(one_person[0])
ok = 0
for pad in ((0, 0), (0, 200), (200, 0)):
    p = cv2.copyMakeBorder(img, 0, pad[0], 0, pad[1], cv2.BORDER_CONSTANT, value=(114,) * 3)
    ok += seen(t[0], found(p))
print(f"TC2  picture shapes: {ok} of 3")
print("TC3  one person:", rate(one_person))
print("TC4  one vehicle:", rate(one_vehicle))
print("TC5  two to four objects, all found:", rate(several))
clean = sum(not found(truth_of(f)[0]) for f in empty)
print(f"TC6  no road object, no box: {clean} of {len(empty)}")
depth = [trial(i, 3.0, same, 0, 0, None)[0] for i in range(20)]
good = sum(p is not None and abs(p.max_depth_cm - 3) < 0.5 for p in depth)
print(f"TC7  3 cm pothole within 0.5 cm: {good} of 20")
print(f"TC8  flat road, no pothole: {sum(not trial(i, 0.0, same, 0, 0, None)[1] for i in range(20))} of 20")
print("TC12 one person, a fifth of the light:",
      rate(one_person, lambda i, t, g: darker(i, g)))
print("TC13 one person, lower half covered:", rate(one_person, cover, upper_seen))
