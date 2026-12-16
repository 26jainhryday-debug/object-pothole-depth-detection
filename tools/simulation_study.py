"""Repeats the simulated depth test many times and prints a table.

    python3 tools/simulation_study.py
"""
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, "pi"), os.path.join(ROOT, "tests")]
import simulate as sim                                   # noqa: E402
from pothole_depth import PotholeDepth, severity         # noqa: E402

RUNS = 20
rng = np.random.default_rng(42)
print("true cm | found | extra | mean measured | mean error | worst error | right severity")
for depth in (0, 1, 2, 3, 4, 5, 6):
    got, found, extra, right = [], 0, 0, 0
    for i in range(RUNS):
        hole = (rng.uniform(-4, 4), rng.uniform(22, 27))
        shake = rng.normal(0, 0.7, 3)
        move = rng.uniform(2, 4)
        radius = rng.uniform(5, 7)
        a, _ = sim.render(0, depth, radius, hole, seed=2 * i, noise=5)
        b, _ = sim.render(move, depth, radius, hole, shake, seed=2 * i + 1, noise=5)
        # the mounting angle is never known perfectly: 1 degree typical error
        m = PotholeDepth(sim.K, sim.HEIGHT, sim.TILT + rng.normal(0, 1.0))
        d = m.depth_map(a, b)
        holes = m.find(d) if d is not None else []
        mine = [p for p in holes if abs(p.distance_cm + p.length_cm / 2 - hole[1]) < 5]
        extra += len(holes) - min(1, len(mine)) if depth else len(holes)
        if depth and mine:
            p = max(mine, key=lambda q: q.max_depth_cm)
            found += 1
            got.append(p.max_depth_cm)
            right += p.severity == severity(depth)
    if depth:
        e = np.abs(np.array(got) - depth)
        print(f"{depth:7d} | {found:2d}/{RUNS} | {extra:5d} | {np.mean(got):13.2f} | "
              f"{e.mean():10.2f} | {e.max():11.2f} | {right}/{found}")
    else:
        print(f"{depth:7d} |   -   | {extra:5d} |")
