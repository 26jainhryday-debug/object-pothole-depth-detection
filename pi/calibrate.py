"""Camera calibration with a printed chessboard.

Print a chessboard with 9 x 6 inner corners (10 x 7 squares) and measure one square.

    python3 pi/calibrate.py lens   --square 2.4    once per camera
    python3 pi/calibrate.py ground --square 2.4    whenever the camera is moved

lens:   hold the board in many positions. Press c to capture (15 or more), q to finish.
ground: lay the board flat on the floor in view and press c. This measures the
        camera height and tilt and saves them in config.json.
"""
import argparse
import json
import os

import cv2
import numpy as np

from camera import ROOT, Camera, Lens, load_config

CORNERS = (9, 6)


def board(square):
    p = np.zeros((CORNERS[0] * CORNERS[1], 3), np.float32)
    p[:, :2] = np.mgrid[0:CORNERS[0], 0:CORNERS[1]].T.reshape(-1, 2) * square
    return p


def corners(gray):
    ok, c = cv2.findChessboardCorners(gray, CORNERS)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, c, (7, 7), (-1, -1), (3, 40, 0.01))


def mounting(points, K, square):
    """Camera height (cm) and tilt (degrees) from a board lying on the floor."""
    ok, rvec, tvec = cv2.solvePnP(board(square), points, K, None)
    n = cv2.Rodrigues(rvec)[0][:, 2]
    height = float(n @ tvec.ravel())
    if height < 0:
        n, height = -n, -height
    roll = float(np.degrees(np.arctan2(n[0], n[1])))
    return height, float(np.degrees(np.arctan2(n[2], np.hypot(n[0], n[1])))), roll


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["lens", "ground"])
    ap.add_argument("--square", type=float, required=True, help="square size in cm")
    ap.add_argument("--source", default="pi")
    args = ap.parse_args()
    cfg = load_config()
    size = (cfg["frame_width"], cfg["frame_height"])
    cam, lens, shots = Camera(args.source, *size), Lens(cfg), []
    if args.step == "ground" and not lens.calibrated:
        raise SystemExit("Run the lens step first.")
    while True:
        frame = cam.read()
        if frame is None:
            break
        if args.step == "ground":
            frame = lens.straighten(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        c = corners(gray)
        if c is not None:
            cv2.drawChessboardCorners(frame, CORNERS, c, True)
        cv2.putText(frame, f"captured {len(shots)}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow("Calibration", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c") and c is not None:
            if args.step == "ground":
                h, tilt, roll = mounting(c, lens.K, args.square)
                print(f"height {h:.1f} cm, tilt {tilt:.1f} deg, roll {roll:.1f} deg")
                if abs(roll) > 3:
                    print("The camera leans sideways. Straighten it and try again.")
                    continue
                cfg["camera_height_cm"], cfg["camera_tilt_deg"] = round(h, 1), round(tilt, 1)
                with open(os.path.join(ROOT, "config.json"), "w") as f:
                    json.dump(cfg, f, indent=2)
                print("Saved in config.json")
                break
            shots.append(c)
    cam.close()
    cv2.destroyAllWindows()
    if args.step == "lens":
        if len(shots) < 10:
            raise SystemExit("Too few pictures. Capture at least 10.")
        err, K, dist, _, _ = cv2.calibrateCamera([board(args.square)] * len(shots),
                                                 shots, size, None, None)
        np.savez(os.path.join(ROOT, cfg["calibration_file"]), K=K, dist=dist, size=size)
        print(f"Saved. Average error {err:.2f} px (below 0.5 is good, above 1 is poor)")


if __name__ == "__main__":
    main()
