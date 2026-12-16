"""How much do real-world conditions disturb the simulated depth measurement?

    python3 tools/condition_study.py

Every row uses 20 simulated potholes, 3 cm deep, and 20 flat roads.
"""
import os
import sys

import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "pi"), os.path.join(ROOT, "tests")]
import simulate as sim                                   # noqa: E402
from pothole_depth import PotholeDepth                   # noqa: E402

RUNS, DEPTH = 20, 3.0
smooth_bowl = sim.bowl
rng0 = np.random.default_rng(7)
bumps = cv2.GaussianBlur(np.pad(rng0.standard_normal((512, 512)), 40, "wrap")
                         .astype(np.float32), (0, 0), 6)[40:-40, 40:-40]
bumps /= bumps.std()


def rough(mm):
    """Road surface with random bumps, `mm` = typical bump height."""
    def surface(x, z, *a):
        u = ((x * 8) % 512).astype(np.float32)
        v = ((z * 8) % 512).astype(np.float32)
        return smooth_bowl(x, z, *a) + mm / 10 * cv2.remap(
            bumps, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return surface


def blur(px):
    k = np.zeros((px, px), np.float32)
    k[:, px // 2] = 1 / px
    return lambda g, r: cv2.filter2D(g, -1, k)


def contrast(c, level, noise):
    """Weaker picture: c = share of contrast left, level = brightness."""
    return lambda g, r: np.clip((g.astype(float) - 110) * c + level
                                + r.normal(0, noise, g.shape), 0, 255).astype(np.uint8)


def same(g, r):
    return g


CASES = [
    ("Normal", same, 0, 0, None),
    ("Camera height entered 1 cm too high", same, 1, 0, None),
    ("Camera tilt entered 3 degrees wrong", same, 0, 3, None),
    ("Motion blur, 5 pixels", blur(5), 0, 0, None),
    ("Motion blur, 15 pixels", blur(15), 0, 0, None),
    ("Dim light (a quarter of the contrast)", contrast(0.25, 40, 3), 0, 0, None),
    ("Plain surface (5% of the contrast)", contrast(0.05, 110, 3), 0, 0, None),
    ("Rough road, 1 mm bumps", same, 0, 0, 1),
    ("Rough road, 3 mm bumps", same, 0, 0, 3),
]


def trial(i, depth, change, dh, dt, mm):
    r = np.random.default_rng(1000 + i)
    hole = (r.uniform(-4, 4), r.uniform(22, 27))
    shake, move, radius = r.normal(0, 0.7, 3), r.uniform(2, 4), r.uniform(5, 7)
    sim.bowl = rough(mm) if mm else smooth_bowl
    a, _ = sim.render(0, depth, radius, hole, seed=2 * i, noise=0)
    b, _ = sim.render(move, depth, radius, hole, shake, seed=2 * i + 1, noise=0)
    sim.bowl = smooth_bowl
    a, b = (np.clip(change(g, r) + r.normal(0, 3, g.shape), 0, 255).astype(np.uint8)
            for g in (a, b))
    m = PotholeDepth(sim.K, sim.HEIGHT + dh, sim.TILT + dt * r.choice([-1, 1]))
    d = m.depth_map(a, b)
    if d is None:
        return None, []
    holes = m.find(d)
    near = [p for p in holes if abs(p.distance_cm + p.length_cm / 2 - hole[1]) < 5]
    return (max(near, key=lambda p: p.max_depth_cm) if near else None), holes


if __name__ == "__main__":
    print("condition | found | mean measured (cm) | mean error (cm) | worst (cm) | "
          "false potholes on flat road")
    for name, *case in CASES:
        got = [p.max_depth_cm for p in (trial(i, DEPTH, *case)[0] for i in range(RUNS)) if p]
        false = sum(bool(trial(i, 0.0, *case)[1]) for i in range(RUNS))
        e = np.abs(np.array(got) - DEPTH) if got else np.array([np.nan])
        print(f"{name:40s} | {len(got):2d}/{RUNS} | {np.mean(got) if got else np.nan:5.2f} | "
              f"{e.mean():5.2f} | {e.max():5.2f} | {false}/{RUNS}", flush=True)
