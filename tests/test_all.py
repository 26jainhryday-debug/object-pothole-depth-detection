"""Run with:  python3 -m pytest tests"""
import importlib.util
import os
import sys
import types

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for folder in ("pi", "tests", "tools"):
    sys.path.insert(0, os.path.join(HERE, "..", folder))

import simulate as sim                                        # noqa: E402
from detector import Found                                    # noqa: E402
from main import command, too_close                           # noqa: E402
from pothole_depth import (PotholeDepth, ground_distance,     # noqa: E402
                           severity)

SHAKE = (0.4, 0.5, -0.4)


def measure(depth, shake=SHAKE, tilt_error=0.0):
    a, truth = sim.render(0, depth, seed=1)
    b, _ = sim.render(3, depth, seed=2, shake=shake)
    m = PotholeDepth(sim.K, sim.HEIGHT, sim.TILT + tilt_error)
    return m.find(m.depth_map(a, b)), truth


@pytest.mark.parametrize("depth", [1.0, 2.0, 3.0, 4.0])
def test_depth_matches_simulation(depth):
    found, truth = measure(depth)
    assert len(found) == 1
    assert found[0].max_depth_cm == pytest.approx(depth, abs=0.2)
    real = truth[truth > 0.6]
    assert found[0].mean_depth_cm == pytest.approx(real.mean(), abs=0.2)


def test_flat_road_has_no_pothole():
    assert measure(0.0)[0] == []


@pytest.mark.parametrize("error", [-3, 3])
def test_small_tilt_error(error):
    found, _ = measure(3.0, tilt_error=error)
    assert len(found) == 1
    assert found[0].max_depth_cm == pytest.approx(3.0, abs=0.4)


def test_turning_on_the_spot_gives_no_depth():
    a, _ = sim.render(0, 3, seed=1)
    b, _ = sim.render(0, 3, seed=2, shake=(0, 3, 0))
    assert PotholeDepth(sim.K, sim.HEIGHT, sim.TILT).depth_map(a, b) is None


def test_moving_sequence():
    m = PotholeDepth(sim.K, sim.HEIGHT, sim.TILT)
    depths = []
    for i in range(24):
        gray, _ = sim.render(i * 0.7, 3.0, hole=(0, 32), seed=i)
        d = m.update(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        if d is not None:
            depths += [p.max_depth_cm for p in m.find(d)]
    assert len(depths) >= 3
    assert np.median(depths) == pytest.approx(3.0, abs=0.3)


def test_boxes_limit_the_search():
    a, _ = sim.render(0, 3, seed=1)
    b, _ = sim.render(3, 3, seed=2)
    m = PotholeDepth(sim.K, sim.HEIGHT, sim.TILT)
    d = m.depth_map(a, b)
    assert len(m.find(d, [(150, 100, 500, 400)])) == 1
    assert m.find(d, [(0, 0, 60, 60)]) == []


def test_ground_distance():
    # the centre of the picture looks down at the tilt angle
    d = ground_distance(320, 240, sim.K, 35.0, 15.0)
    assert d == pytest.approx(15 / np.tan(np.radians(35)), abs=0.01)
    assert ground_distance(320, 0, sim.K, 10.0, 15.0) is None


def test_severity_limits():
    assert [severity(x) for x in (2.4, 2.5, 5.0, 5.1)] == ["low", "moderate",
                                                           "moderate", "high"]


def test_stop_rule():
    near = Found("person", "pedestrian", 0.9, (10, 10, 50, 300), 20.0)
    far = Found("person", "pedestrian", 0.9, (10, 10, 50, 200), 90.0)
    cut = Found("person", "pedestrian", 0.9, (10, 10, 50, 480), None)
    sign = Found("stop sign", "sign", 0.9, (10, 10, 50, 480), None)
    assert too_close([near], [], 25, 480) == "person"
    assert too_close([cut], [], 25, 480) == "person"
    assert too_close([far, sign], [], 25, 480) is None


def test_keys():
    cfg = {"drive_speed": 40, "turn_speed": 50}
    assert command(ord("w"), (0, 0), cfg) == (40, 40)
    assert command(255, (40, 40), cfg) == (40, 40)      # no key: keep going
    assert command(ord(" "), (40, 40), cfg) == (0, 0)


def load_esp32(monkeypatch, typed):
    """Load the ESP32 program with stand-ins for the MicroPython modules."""
    duty, clock = {}, [0]

    class Pin:
        OUT = 1

        def __init__(self, n, mode=None, value=0):
            self.n, self.v = n, value

        def value(self, v):
            self.v = v

    class PWM:
        def __init__(self, pin, freq, duty_u16):
            self.n = pin.n
            duty[self.n] = [duty_u16]

        def duty_u16(self, v):
            duty[self.n].append(v)

    chars = list(typed)

    class Poll:
        def register(self, *a):
            pass

        def poll(self, ms):
            clock[0] += ms
            if clock[0] > 5000:
                raise KeyboardInterrupt
            return bool(chars)

    monkeypatch.setitem(sys.modules, "machine", types.SimpleNamespace(Pin=Pin, PWM=PWM))
    monkeypatch.setitem(sys.modules, "uselect",
                        types.SimpleNamespace(poll=Poll, POLLIN=1))
    spec = importlib.util.spec_from_file_location(
        "esp32_main", os.path.join(HERE, "..", "esp32", "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.time = types.SimpleNamespace(ticks_ms=lambda: clock[0],
                                     ticks_diff=lambda a, b: a - b)
    mod.sys = types.SimpleNamespace(stdin=types.SimpleNamespace(
        read=lambda n: chars.pop(0)))
    return mod, duty


def test_esp32_parse(monkeypatch):
    mod, _ = load_esp32(monkeypatch, "")
    assert mod.parse("M 40 -40") == (40, -40)
    assert mod.parse("M 400 0") == (100, 0)
    for bad in ("", "M 1", "X 1 2", "M a b"):
        assert mod.parse(bad) is None


def test_esp32_stops_when_link_is_lost(monkeypatch, capsys):
    mod, duty = load_esp32(monkeypatch, "M 50 50\n")
    with pytest.raises(KeyboardInterrupt):
        mod.run()
    assert "TIMEOUT" in capsys.readouterr().out
    assert max(duty[25]) > 0 and duty[25][-1] == 0 and duty[13][-1] == 0


def test_esp32_directions(monkeypatch):
    mod, _ = load_esp32(monkeypatch, "")
    left = mod.Side(*mod.LEFT)
    for speed, pins in ((50, (1, 0)), (-50, (0, 1)), (0, (0, 0))):
        left.set(speed)
        assert (left.a.v, left.b.v) == pins


def test_training_labels(tmp_path):
    from train_pothole import to_yolo
    f = tmp_path / "a.xml"
    f.write_text("<annotation><size><width>100</width><height>200</height></size>"
                 "<object><name>D40</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
                 "<xmax>30</xmax><ymax>60</ymax></bndbox></object>"
                 "<object><name>D00</name><bndbox><xmin>1</xmin><ymin>2</ymin>"
                 "<xmax>3</xmax><ymax>6</ymax></bndbox></object></annotation>")
    assert to_yolo(str(f)) == ["0 0.200000 0.200000 0.200000 0.200000"]


def test_board_gives_camera_height_and_tilt():
    from calibrate import board, mounting
    a = np.radians(35.0)
    R = np.array([[1, 0, 0], [0, -np.sin(a), np.cos(a)], [0, np.cos(a), np.sin(a)]])
    pts = board(2.4) @ R.T + np.array([-9.0, 0, 0]) + 26.0 * np.array([0, 0, 1.0])
    px = pts @ sim.K.T
    px = (px[:, :2] / px[:, 2:]).astype(np.float32).reshape(-1, 1, 2)
    h, tilt, roll = mounting(px, sim.K, 2.4)
    assert tilt == pytest.approx(35, abs=0.1)
    assert h == pytest.approx(26 * np.sin(a), abs=0.1)
    assert abs(roll) < 0.1
