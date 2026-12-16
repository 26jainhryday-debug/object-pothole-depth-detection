"""Object detection with YOLOv8."""
from dataclasses import dataclass

from pothole_depth import ground_distance

# The COCO classes that matter on a road, and how the project groups them
GROUPS = {
    "person": "pedestrian",
    "bicycle": "vehicle", "car": "vehicle", "motorcycle": "vehicle",
    "bus": "vehicle", "truck": "vehicle",
    "cat": "obstacle", "dog": "obstacle", "cow": "obstacle",
    "horse": "obstacle", "sheep": "obstacle", "bench": "obstacle",
    "chair": "obstacle", "potted plant": "obstacle", "suitcase": "obstacle",
    "traffic light": "sign", "stop sign": "sign",
}


@dataclass
class Found:
    label: str
    group: str
    score: float
    box: tuple
    distance_cm: float | None


class ObjectDetector:
    def __init__(self, weights, size, conf):
        from ultralytics import YOLO
        self.model, self.size, self.conf = YOLO(weights, task="detect"), size, conf

    def boxes(self, frame):
        r = self.model(frame, imgsz=self.size, conf=self.conf, verbose=False)[0]
        for xyxy, cls, score in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
                                    r.boxes.conf.tolist()):
            yield r.names[int(cls)], score, tuple(xyxy)

    def detect(self, frame, K, tilt, height):
        out = []
        for name, score, box in self.boxes(frame):
            if name not in GROUPS:
                continue
            # The bottom of the box is taken as the point touching the road.
            # If the object runs off the bottom edge, that point is not visible.
            dist = None
            if GROUPS[name] != "sign" and box[3] < frame.shape[0] - 3:
                dist = ground_distance((box[0] + box[2]) / 2, box[3], K, tilt, height)
            out.append(Found(name, GROUPS[name], score, box, dist))
        return out
