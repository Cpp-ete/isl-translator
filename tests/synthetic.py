"""Synthetic signer: generates landmark sequences in the exact wire format the browser sends.

Each synthetic "sign" has a hand shape (finger curls), a dominant hand, and a wrist
trajectory. Some signs share a hand shape and differ only by motion, others share motion
and differ only by shape - so both cues must be used to classify them.
"""
from __future__ import annotations

import numpy as np

ASPECT = 16 / 9
BODY_C = np.array([0.5 * ASPECT, 0.50])   # mid-shoulder in image-height units
SHOULDER_W = 0.34
HAND_SIZE = 0.11                           # wrist -> middle MCP


def hand_points(curls: list[float], spread: float = 0.0) -> np.ndarray:
    """21x3 hand in its own frame (wrist at origin, fingers pointing to -y = up)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    bases = [(-0.55, -0.35), (-0.30, -0.95), (0.0, -1.0), (0.28, -0.93), (0.55, -0.82)]
    seg = [0.55, 0.38, 0.30, 0.25]
    for f in range(5):
        bx, by = bases[f]
        x, y = bx * HAND_SIZE, by * HAND_SIZE
        ang = np.deg2rad(spread * (f - 2) * 6)
        pts[1 + 4 * f] = (x, y, 0)
        a = ang
        for k in range(3):
            a += curls[f] * (0.55 + 0.25 * k)
            x += np.sin(a) * seg[k + 1] * HAND_SIZE * (-1 if f == 0 else 1) * (1 if f else 0.8)
            y -= np.cos(a) * seg[k + 1] * HAND_SIZE
            z = -curls[f] * 0.02 * (k + 1)
            pts[2 + 4 * f + k] = (x, y, z)
    return pts


def make_sign_specs(n: int, seed: int = 3) -> list[dict]:
    rng = np.random.default_rng(seed)
    shapes = [rng.uniform(0.0, 1.3, size=5).round(2).tolist() for _ in range(max(4, n // 2))]
    specs = []
    for i in range(n):
        shape = shapes[i % len(shapes)]            # shapes are reused across signs
        kind = (i // len(shapes)) % 3              # ... with different motion types
        start = rng.uniform([-0.9, -0.2], [0.9, 1.2])
        end = start + (0 if kind == 0 else 1) * rng.uniform(-0.9, 0.9, size=2)
        specs.append({
            "id": f"s{i}",
            "curls": shape,
            "hand": "r" if i % 5 else "l",
            "start": start,
            "end": end,
            "circle": 0.0 if kind != 2 else rng.uniform(0.25, 0.5),
            "two_hands": i % 7 == 0,
        })
    return specs


def _wrist_path(spec, u: np.ndarray, rng, mirror_sign: float = 1.0) -> np.ndarray:
    p0, p1 = spec["start"], spec["end"]
    ease = (1 - np.cos(np.pi * u)) / 2 if (p0 != p1).any() else u * 0
    path = p0[None, :] + (p1 - p0)[None, :] * ease[:, None]
    if spec["circle"]:
        r = spec["circle"]
        path = path + r * np.stack([np.cos(2 * np.pi * u) - 1, np.sin(2 * np.pi * u)], axis=1)
    return path


def make_sample(spec: dict, rng: np.random.Generator, n_idle: tuple[int, int] = (3, 9)) -> list[dict]:
    t_len = int(rng.integers(18, 46))
    u = np.linspace(0, 1, t_len)
    scale = rng.uniform(0.85, 1.2)
    centre = BODY_C + rng.normal(0, 0.03, 2)
    sh_w = SHOULDER_W * scale
    tilt = np.deg2rad(rng.normal(0, 3))
    rot = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])

    path = _wrist_path(spec, u, rng)
    path = path + rng.normal(0, 0.05, 2)[None, :]
    wrist_xy = centre[None, :] + (path * sh_w) @ rot.T

    base = hand_points([c + rng.normal(0, 0.06) for c in spec["curls"]], spread=rng.normal(0, 0.2))
    frames: list[dict] = []

    def pose_row(wl, wr):
        nose = centre + np.array([0, -0.25 * scale])
        sl = centre + np.array([-sh_w / 2, 0.0])
        sr = centre + np.array([sh_w / 2, 0.0])
        el = sl + np.array([-0.03, 0.22 * scale])
        er = sr + np.array([0.03, 0.22 * scale])
        pts = [nose, sl, sr, el, er, wl if wl is not None else sl + [-0.04, 0.5],
               wr if wr is not None else sr + [0.04, 0.5]]
        return [float(v) for p in pts for v in (p[0], p[1], 0.0)]

    def hand_row(wxy, wobble):
        h = base * scale + rng.normal(0, 0.0015, base.shape).astype(np.float32)
        h = h.copy()
        h[:, :2] = h[:, :2] @ rot.T + wxy + wobble
        return [float(v) for v in h.reshape(-1)]

    for _ in range(int(rng.integers(*n_idle))):
        frames.append({"l": None, "r": None, "p": pose_row(None, None)})
    for t in range(t_len):
        wob = rng.normal(0, 0.002, 2)
        row = {"l": None, "r": None}
        w = wrist_xy[t]
        lw = rw = None
        if spec["hand"] == "r" or spec["two_hands"]:
            row["r"] = hand_row(w, wob)
            rw = w
        if spec["hand"] == "l":
            row["l"] = hand_row(w, wob)
            lw = w
        if spec["two_hands"]:
            wl = centre + np.array([-0.5 * sh_w, 0.55 * sh_w]) + rng.normal(0, 0.01, 2)
            row["l"] = hand_row(wl, wob)
            lw = wl
        if rng.random() < 0.03:  # tracker hiccup
            row["l"] = row["r"] = None if not spec["two_hands"] else row["l"]
        row["p"] = pose_row(lw, rw)
        frames.append(row)
    for _ in range(int(rng.integers(*n_idle))):
        frames.append({"l": None, "r": None, "p": pose_row(None, None)})
    return frames
