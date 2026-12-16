"""Camera input: Raspberry Pi camera module, USB camera or a saved video."""
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_config(path=None):
    with open(path or os.path.join(ROOT, "config.json")) as f:
        return json.load(f)


class Camera:
    """source: "pi", a USB camera number such as "0", or a video file."""

    def __init__(self, source, width, height):
        self.size = (width, height)
        self.pi = self.cap = None
        if source == "pi":
            from picamera2 import Picamera2   # installed with Raspberry Pi OS
            self.pi = Picamera2()
            # "RGB888" in picamera2 gives arrays in the B, G, R order OpenCV uses
            self.pi.configure(self.pi.create_video_configuration(
                main={"size": self.size, "format": "RGB888"}))
            self.pi.start()
        else:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if not self.cap.isOpened():
                raise SystemExit(f"Cannot open camera or video: {source}")
            if source.isdigit():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self):
        if self.pi:
            return self.pi.capture_array("main")
        ok, frame = self.cap.read()
        if not ok:
            return None
        if (frame.shape[1], frame.shape[0]) != self.size:
            frame = cv2.resize(frame, self.size)
        return frame

    def close(self):
        if self.pi:
            self.pi.stop()
        else:
            self.cap.release()


class Lens:
    """Lens values from calibrate.py, or a rough guess from the viewing angle."""

    def __init__(self, cfg):
        w, h = cfg["frame_width"], cfg["frame_height"]
        path = os.path.join(ROOT, cfg["calibration_file"])
        self.calibrated = os.path.exists(path)
        self.maps = None
        if self.calibrated:
            data = np.load(path)
            if tuple(data["size"]) != (w, h):
                raise SystemExit("camera.npz was made for another picture size. "
                                 "Run calibrate.py lens again.")
            self.K = data["K"]
            self.maps = cv2.initUndistortRectifyMap(
                self.K, data["dist"], None, self.K, (w, h), cv2.CV_16SC2)
        else:
            f = w / 2 / np.tan(np.radians(cfg["lens_fov_deg"] / 2))
            self.K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])

    def straighten(self, frame):
        if self.maps is None:
            return frame
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)
