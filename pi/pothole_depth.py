"""Measure pothole depth with one moving camera.

Idea: the road is (almost) flat, so two pictures taken a few centimetres apart
are related by a homography. After lining the two pictures up with it, road
pixels match exactly. Pixels inside a pothole do not, because they lie below the
road, and the size of the leftover shift tells us how far below.

The camera height above the road is known, which turns the result into
centimetres. No depth sensor or wheel encoder is needed.

Camera axes: x right, y down, z forward. Lengths are in centimetres.
"""
from dataclasses import dataclass

import cv2
import numpy as np


def severity(depth_cm):
    """Severity levels of the FHWA LTPP distress manual (25 mm and 50 mm)."""
    if depth_cm < 2.5:
        return "low"
    if depth_cm <= 5.0:
        return "moderate"
    return "high"


@dataclass
class Pothole:
    box: tuple          # x1, y1, x2, y2 in pixels
    max_depth_cm: float  # 95th percentile, so one bad pixel cannot set it
    mean_depth_cm: float
    width_cm: float
    length_cm: float
    distance_cm: float   # along the road, from below the camera to the near edge

    @property
    def severity(self):
        return severity(self.max_depth_cm)


def road_normal(tilt_deg):
    """Unit vector from the camera to the road, for a camera tilted down."""
    a = np.radians(tilt_deg)
    return np.array([0.0, np.cos(a), np.sin(a)])


def ground_distance(u, v, K, tilt_deg, height_cm):
    """Distance along the road to the point seen at pixel (u, v), or None."""
    ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
    down = road_normal(tilt_deg) @ ray
    if down <= 1e-3:                      # at or above the horizon
        return None
    point = ray * height_cm / down
    a = np.radians(tilt_deg)
    return float(point @ np.array([0.0, -np.sin(a), np.cos(a)]))


class PotholeDepth:
    def __init__(self, K, height_cm, tilt_deg, min_shift_px=22, max_shift_px=70,
                 min_depth_cm=0.6, min_size_cm=3.0, max_range_cm=None):
        self.K = np.asarray(K, float)
        self.Ki = np.linalg.inv(self.K)
        self.h = float(height_cm)
        self.n = road_normal(tilt_deg)
        self.min_shift, self.max_shift = min_shift_px, max_shift_px
        self.min_depth, self.min_size = min_depth_cm, min_size_cm
        # far away, a small tilt error looks like a dip, so stay close
        self.max_range = max_range_cm or 3 * self.h
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.reset()

    # ---------- choosing the two pictures ----------
    def reset(self):
        self.key = self.key_pts = self.cur = self.cur_pts = None

    def _start(self, gray, ignore):
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in ignore:     # cars and people are not road
            mask[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)] = 0
        pts = cv2.goodFeaturesToTrack(gray, 600, 0.01, 9, mask=mask)
        self.key = self.cur = gray
        self.key_pts = self.cur_pts = pts

    def update(self, frame, ignore=()):
        """Feed every frame. Returns a depth map (cm) when the car has moved
        far enough, otherwise None. Use find() on the returned map."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if self.key is None or self.key_pts is None or len(self.key_pts) < 60:
            self._start(gray, ignore)
            return None
        new, ok, _ = cv2.calcOpticalFlowPyrLK(self.cur, gray, self.cur_pts, None,
                                              winSize=(21, 21), maxLevel=4)
        ok = ok.ravel() == 1
        self.key_pts, self.cur_pts, self.cur = self.key_pts[ok], new[ok], gray
        if ok.sum() < 60:
            self._start(gray, ignore)
            return None
        shift = np.median(np.linalg.norm(self.cur_pts - self.key_pts, axis=2))
        if shift < self.min_shift:
            return None
        depth = None
        if shift <= self.max_shift:
            # The depth map belongs to the newest frame, so that boxes can be
            # drawn on what the user sees now. Hence "current" comes first.
            depth = self.depth_map(gray, self.key, self.cur_pts, self.key_pts)
        self._start(gray, ignore)
        return depth

    # ---------- geometry ----------
    def depth_map(self, img1, img2, pts1=None, pts2=None):
        """Depth below the road (cm) for each pixel of img1; NaN if unknown."""
        if pts1 is None:
            pts1 = cv2.goodFeaturesToTrack(img1, 600, 0.01, 9)
            if pts1 is None:
                return None
            pts2 = None
        # refine the matches directly between the two pictures
        p2, ok, _ = cv2.calcOpticalFlowPyrLK(
            img1, img2, pts1, None if pts2 is None else pts2.copy(),
            winSize=(21, 21), maxLevel=4,
            flags=0 if pts2 is None else cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = ok.ravel() == 1
        if ok.sum() < 40:
            return None
        H, inl = cv2.findHomography(pts1[ok], p2[ok], cv2.RANSAC, 1.0)
        if H is None or inl.sum() < 30 or inl.mean() < 0.4:
            return None                   # no clear flat road in view

        R, t = self._motion(H)
        if np.linalg.norm(t) < 0.02 * self.h:
            return None                   # turned on the spot: no depth cue

        # line picture 2 up with picture 1, then find the leftover shift
        rows, cols = img1.shape
        lined = cv2.warpPerspective(img2, H, (cols, rows),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        seen = cv2.warpPerspective(np.full_like(img2, 255), H, (cols, rows),
                                   flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        seen = cv2.erode(seen, np.ones((15, 15), np.uint8)) > 0
        rest = self.flow.calc(img1, lined, None)

        # triangulate every pixel: Z * (x2 x R x1) = -(x2 x t)
        u, v = np.meshgrid(np.arange(cols, dtype=float), np.arange(rows, dtype=float))
        one = np.ones_like(u)
        ray1 = np.stack([u, v, one], -1) @ self.Ki.T
        ray2 = (np.stack([u + rest[..., 0], v + rest[..., 1], one], -1)
                @ (self.Ki @ H).T)
        ray2 /= ray2[..., 2:]
        a = np.cross(ray2, ray1 @ R.T)
        b = np.cross(ray2, np.broadcast_to(t, ray2.shape))
        Z = -(a * b).sum(-1) / np.maximum((a * a).sum(-1), 1e-12)
        pts = ray1 * Z[..., None]

        # how many pixels does 1 cm of depth shift this pixel? Skip blind areas
        down = ray1 @ self.n
        road = ray1 * (self.h / np.maximum(down, 1e-3))[..., None]
        deeper = road * (1 + 1 / self.h)
        gain = np.linalg.norm(self._project(road @ R.T + t)
                              - self._project(deeper @ R.T + t), axis=-1)
        near = road @ self._ahead() < self.max_range
        good = seen & near & (down > 0.05) & (Z > 0) & (gain > 0.5) & np.isfinite(Z)
        if good.mean() < 0.05:
            return None

        # measure from the road actually seen, which corrects a small tilt error
        normal = self._fit_road(pts[good])
        depth = pts @ normal * self.h - self.h
        depth[~good] = np.nan
        self.points = pts
        return depth

    def _ahead(self):
        """Unit vector along the road, away from the car."""
        return np.array([0.0, -self.n[2], self.n[1]])

    def _project(self, P):
        p = P @ self.K.T
        return p[..., :2] / p[..., 2:]

    def _motion(self, H):
        """Camera rotation and movement (cm) from the road homography."""
        M = self.Ki @ H @ self.K
        side = np.array([1.0, 0.0, 0.0])
        front = np.cross(self.n, side)
        a, b = M @ side, M @ front
        scale = np.sqrt(np.linalg.norm(a) * np.linalg.norm(b))
        if np.linalg.det(M) < 0:
            scale = -scale
        a, b = a / scale, b / scale
        U, _, Vt = np.linalg.svd(np.stack([a, b, np.cross(a, b)], 1)
                                 @ np.stack([side, front, np.cross(side, front)], 1).T)
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        t = (M @ self.n / scale - R @ self.n) * self.h
        return R, t

    @staticmethod
    def _fit_road(P):
        """Fit m.X = 1 to the road, ignoring points that are off it."""
        P = P[:: max(1, len(P) // 20000)]
        keep = np.ones(len(P), bool)
        for _ in range(6):
            m, *_ = np.linalg.lstsq(P[keep], np.ones(keep.sum()), rcond=None)
            err = np.abs(P @ m - 1)
            keep = err < max(2.0 * np.median(err), 0.004)
        return m

    # ---------- potholes ----------
    def find(self, depth, boxes=None):
        """List potholes. With boxes from a trained detector only those places
        are measured; without them every dip in the road is reported."""
        dip = cv2.medianBlur(np.nan_to_num(depth, nan=0.0).astype(np.float32), 5)
        mask = ((dip > self.min_depth) & np.isfinite(depth)).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        found = []
        if boxes is None:
            count, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
            for i in range(1, count):
                x, y, w, h, _ = stats[i]
                found.append(self._measure(dip, lab == i, (x, y, x + w, y + h)))
        else:
            for x1, y1, x2, y2 in boxes:
                part = np.zeros_like(mask, bool)
                area = np.s_[max(0, int(y1)):int(y2), max(0, int(x1)):int(x2)]
                part[area] = mask[area] > 0
                found.append(self._measure(dip, part, (x1, y1, x2, y2)))
        return [p for p in found if p]

    def _measure(self, dip, where, box):
        if where.sum() < 80:
            return None
        P, d = self.points[where], dip[where]
        x = np.percentile(P[:, 0], [1, 99])
        z = np.percentile(P @ self._ahead(), [1, 99])
        width, length = float(np.ptp(x)), float(np.ptp(z))
        if min(width, length) < self.min_size:
            return None
        return Pothole(tuple(int(i) for i in box), float(np.percentile(d, 95)),
                       float(d.mean()), width, length, float(z[0]))
