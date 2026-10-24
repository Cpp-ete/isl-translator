"""Data augmentation on raw landmark sequences.

With only a few dozen recordings per sign this is what makes training feasible: each
real sample is expanded into many plausible variations (different camera distance,
tilt, signer position, speed profile, tracking jitter and dropped detections).
"""
from __future__ import annotations

import numpy as np

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]


def _time_warp(arrays: Arrays, rng: np.random.Generator) -> Arrays:
    t_len = arrays[0].shape[0]
    if t_len < 4:
        return arrays
    speed = rng.uniform(0.55, 1.45, size=t_len)
    warp = np.cumsum(speed)
    warp = (warp - warp[0]) / (warp[-1] - warp[0])
    idx = np.interp(np.linspace(0, 1, t_len), warp, np.arange(t_len))
    idx = np.clip(np.round(idx).astype(int), 0, t_len - 1)
    return tuple(a[idx] for a in arrays)  # type: ignore[return-value]


def augment_sequence(arrays: Arrays, rng: np.random.Generator, mirror: bool = False) -> Arrays:
    left, right, pose = (a.copy() for a in arrays)

    if mirror and rng.random() < 0.5:
        # horizontal flip with hand swap (helps left-handed signers)
        allx = np.concatenate([a[..., 0].ravel() for a in (left, right, pose)])
        cx = np.nanmean(allx)
        for a in (left, right, pose):
            a[..., 0] = 2 * cx - a[..., 0]
        left, right = right, left
        # pose points are L/R pairs: swap shoulders, elbows, wrists
        pose = pose[:, [0, 2, 1, 4, 3, 6, 5], :]

    left, right, pose = _time_warp((left, right, pose), rng)

    # global similarity transform in the image plane (same for hands and pose)
    ang = np.deg2rad(rng.uniform(-9, 9))
    s = rng.uniform(0.88, 1.12)
    shift = rng.normal(0, 0.03, size=2)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float32)
    allxy = np.concatenate([a[..., :2].reshape(-1, 2) for a in (left, right, pose)])
    centre = np.nanmean(allxy, axis=0)
    for a in (left, right, pose):
        xy = a[..., :2] - centre
        a[..., :2] = (xy @ rot.T) * s + centre + shift
        a[..., 2] *= s

    # per-sample "signer style" bias on the hand shape, plus per-frame tracking jitter
    for a in (left, right):
        a += rng.normal(0, 0.0015, size=(1, 1, 3)).astype(np.float32)
        a += rng.normal(0, 0.0025, size=a.shape).astype(np.float32)
    pose += rng.normal(0, 0.003, size=pose.shape).astype(np.float32)

    # randomly drop detections in a few frames (tracker losing a hand)
    t_len = left.shape[0]
    for a in (left, right):
        drop = rng.random(t_len) < 0.04
        a[drop] = np.nan
    return left, right, pose
