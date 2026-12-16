"""Draws a textured road with a bowl-shaped pothole, seen by a virtual camera.

Used to check pothole_depth.py against a depth that is known exactly. Passing
this does not prove accuracy on a real road; measure real holes for that.
"""
import cv2
import numpy as np

W, H = 640, 480
K = np.array([[554.0, 0, 320], [0, 554.0, 240], [0, 0, 1]])   # 60 degree lens
HEIGHT, TILT = 15.0, 35.0


def texture(seed=1, size=2048):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    for s, a in ((2, 1.0), (5, 1.0), (14, 1.2), (60, 1.0)):
        edge = 4 * s                      # wrap round, so that tiles join up
        g = np.pad(rng.standard_normal((size, size)).astype(np.float32), edge, "wrap")
        g = cv2.GaussianBlur(g, (0, 0), s / 2)[edge:-edge, edge:-edge]
        img += a * g / g.std()
    return np.clip(110 + 22 * img, 0, 255).astype(np.float32)


TEX = texture()
TEX_PX_PER_CM = 16


def bowl(x, z, depth, radius, cx, cz):
    """Depth below the road at road position x (right), z (ahead)."""
    r = np.hypot(x - cx, z - cz) / radius
    return np.where(r < 1, depth * (1 - r ** 4), 0.0)


def rot(pitch, yaw, roll):
    cx, sx = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cz, sz = np.cos(roll), np.sin(roll)
    return (np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
            @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]))


def render(ahead=0.0, depth=3.0, radius=6.0, hole=(0.0, 24.0), shake=(0, 0, 0),
           noise=3.0, seed=0, height=HEIGHT, tilt=TILT, side=0.0):
    """Picture from a camera moved `ahead` cm. World: x right, y down, z ahead,
    road at y = 0, camera at y = -height. `shake` = pitch, yaw, roll in degrees."""
    a = np.radians(tilt)
    cam_to_world = np.array([[1, 0, 0], [0, np.cos(a), np.sin(a)],
                             [0, -np.sin(a), np.cos(a)]]) @ rot(*np.radians(shake))
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    ray = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ cam_to_world.T
    ray_y = np.maximum(ray[..., 1], 1e-3)
    s = height / ray_y
    for _ in range(60):                   # walk down to the surface
        x, z = side + ray[..., 0] * s, ahead + ray[..., 2] * s
        s = 0.5 * s + 0.5 * (height + bowl(x, z, depth, radius, *hole)) / ray_y
    x, z = side + ray[..., 0] * s, ahead + ray[..., 2] * s
    size = TEX.shape[0]
    img = cv2.remap(TEX, ((x * TEX_PX_PER_CM) % size).astype(np.float32),
                    ((z * TEX_PX_PER_CM) % size).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    img[ray[..., 1] < 0.02] = 200         # sky
    img = img + np.random.default_rng(seed).normal(0, noise, img.shape)
    truth = bowl(x, z, depth, radius, *hole)
    return np.clip(img, 0, 255).astype(np.uint8), truth
