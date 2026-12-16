"""Object and pothole depth detection: main program for the Raspberry Pi 5.

    python3 pi/main.py                          camera module + motors
    python3 pi/main.py --source 0 --no-motors   USB camera on a desk
    python3 pi/main.py --source road.mp4 --no-motors

Keys (click the video window first):
    w / s  forward / back      a / d  turn left / right     space  stop
    p      save a picture      q      quit
"""
import argparse
import csv
import os
import time
from datetime import datetime

import cv2

from camera import ROOT, Camera, Lens, load_config
from detector import ObjectDetector
from motors import Motors, NoMotors
from pothole_depth import PotholeDepth

COLOURS = {"pedestrian": (0, 0, 255), "vehicle": (255, 160, 0),
           "obstacle": (0, 200, 255), "sign": (200, 200, 200)}


def command(key, now, cfg):
    f, t = cfg["drive_speed"], cfg["turn_speed"]
    return {ord("w"): (f, f), ord("s"): (-f, -f), ord("a"): (-t, t),
            ord("d"): (t, -t), ord(" "): (0, 0)}.get(key, now)


def too_close(objects, potholes, limit, frame_height):
    """Reason to stop, or None."""
    for o in objects:
        if o.group == "sign":
            continue
        cut_off = o.box[3] >= frame_height - 3     # touches the bottom edge
        if cut_off or (o.distance_cm is not None and o.distance_cm < limit):
            return o.label
    for p in potholes:
        if p.severity != "low" and p.distance_cm < limit:
            return "pothole"
    return None


def text(img, words, xy, colour, scale=0.5):
    x, y = xy
    for dx, dy, c in ((-1, 0, (0, 0, 0)), (1, 0, (0, 0, 0)), (0, -1, (0, 0, 0)),
                      (0, 1, (0, 0, 0)), (0, 0, colour)):      # black outline
        cv2.putText(img, words, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, c, 1, cv2.LINE_AA)


def draw(img, objects, potholes, fps, note):
    for o in objects:
        x1, y1, x2, y2 = map(int, o.box)
        c = COLOURS[o.group]
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 2)
        far = "" if o.distance_cm is None else f" {o.distance_cm:.0f} cm"
        text(img, f"{o.label} {o.score:.2f}{far}", (x1, max(14, y1 - 6)), c)
    for p in potholes:
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
        text(img, f"pothole {p.max_depth_cm:.1f} cm deep ({p.severity})",
             (x1, max(14, y1 - 6)), (255, 0, 255))
    text(img, f"{fps:.1f} FPS  {note}", (8, 20), (0, 255, 0), 0.6)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="pi", help="pi, a camera number or a video file")
    ap.add_argument("--config", help="another config file")
    ap.add_argument("--no-motors", action="store_true")
    ap.add_argument("--no-window", action="store_true", help="run without a screen")
    ap.add_argument("--no-objects", action="store_true", help="pothole depth only")
    args = ap.parse_args()
    cfg = load_config(args.config)

    lens = Lens(cfg)
    if not lens.calibrated:
        print("Note: camera.npz not found. Depths are rough until you run calibrate.py.")
    K, tilt, height = lens.K, cfg["camera_tilt_deg"], cfg["camera_height_cm"]
    objects_model = None if args.no_objects else ObjectDetector(
        cfg["object_model"], cfg["input_size"], cfg["confidence"])
    pothole_model = ObjectDetector(cfg["pothole_model"], cfg["input_size"],
                                   cfg["confidence"]) if cfg["pothole_model"] else None
    meter = PotholeDepth(K, height, tilt)

    folder = os.path.join(ROOT, cfg["log_folder"], datetime.now().strftime("%Y%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    log_file = open(os.path.join(folder, "detections.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["time_s", "type", "label", "score", "distance_cm", "max_depth_cm",
                  "mean_depth_cm", "width_cm", "length_cm", "severity"])

    camera = Camera(args.source, cfg["frame_width"], cfg["frame_height"])
    motors = NoMotors() if args.no_motors else Motors(cfg["serial_port"])
    speed, potholes, seen_at, count = (0, 0), [], 0.0, 0
    start = last = time.time()
    fps, view = 0.0, None
    try:
        while True:
            frame = camera.read()
            if frame is None:
                break
            frame = lens.straighten(frame)
            count += 1
            objects = objects_model.detect(frame, K, tilt, height) if objects_model else []

            depth = meter.update(frame, [o.box for o in objects])
            now = time.time()
            if depth is not None:
                boxes = None
                if pothole_model:
                    boxes = [b for _, _, b in pothole_model.boxes(frame)]
                potholes, seen_at = meter.find(depth, boxes), now
                for p in potholes:
                    log.writerow([f"{now - start:.2f}", "pothole", "pothole", "",
                                  f"{p.distance_cm:.1f}", f"{p.max_depth_cm:.2f}",
                                  f"{p.mean_depth_cm:.2f}", f"{p.width_cm:.1f}",
                                  f"{p.length_cm:.1f}", p.severity])
            elif now - seen_at > 1.0:
                potholes = []             # old boxes no longer match the view
            for o in objects:
                log.writerow([f"{now - start:.2f}", "object", o.label, f"{o.score:.2f}",
                              "" if o.distance_cm is None else f"{o.distance_cm:.1f}",
                              "", "", "", "", ""])

            reason = too_close(objects, potholes, cfg["stop_distance_cm"], frame.shape[0])
            forward = speed[0] > 0 and speed[1] > 0
            if reason and forward:
                speed = (0, 0)
            motors.drive(*speed)

            fps = 0.9 * fps + 0.1 / max(now - last, 1e-3) if count > 2 else 0.0
            last = now
            view = draw(frame.copy(), objects, potholes, fps,
                        f"STOP: {reason}" if reason else "")
            if depth is not None and potholes:
                cv2.imwrite(os.path.join(folder, f"pothole_{count:05d}.jpg"), view)
            if not args.no_window:
                cv2.imshow("Object and pothole depth detection", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("p"):
                    cv2.imwrite(os.path.join(folder, f"view_{count:05d}.jpg"), view)
                speed = command(key, speed, cfg)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            motors.close()
        finally:
            camera.close()
            log_file.close()
            cv2.destroyAllWindows() if not args.no_window else None
    seconds = time.time() - start
    print(f"{count} frames in {seconds:.1f} s = {count / max(seconds, 1e-3):.1f} FPS average")
    print("Saved in", folder)


if __name__ == "__main__":
    main()
