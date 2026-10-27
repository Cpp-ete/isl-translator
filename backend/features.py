"""Landmark sequence -> fixed-size feature vector.

Wire format (one dict per video frame, produced by the browser):
    {"l": [63 floats] | null,    # left-labelled hand, 21 landmarks x (x, y, z)
     "r": [63 floats] | null,    # right-labelled hand
     "p": [21 floats] | null}    # 7 pose points x (x, y, z): nose, L/R shoulder,
                                 # L/R elbow, L/R wrist
x is already multiplied by the video aspect ratio in the browser, so x and y are
in the same units ("image heights").

Pipeline: parse -> trim to frames with a hand -> fill gaps -> normalise (relative to
the shoulders, scaled by shoulder width) -> per-frame features -> resample to a fixed
number of time steps -> flatten.
"""
from __future__ import annotations

import numpy as np

from . import config

N_LM = 21
N_POSE = 7
POSE_NOSE, POSE_LSH, POSE_RSH = 0, 1, 2
MID_MCP = 9  # middle-finger MCP, used to measure hand size
EPS = 1e-6

Arrays = tuple[np.ndarray, np.ndarray, np.ndarray]


def parse_frames(frames: list[dict]) -> Arrays:
    """Convert wire frames to arrays L[T,21,3], R[T,21,3], P[T,7,3] (NaN = missing)."""
    t_len = len(frames)
    if t_len == 0:
        raise ValueError("empty sequence")
    if t_len > config.MAX_FRAMES:
        raise ValueError(f"sequence too long ({t_len} > {config.MAX_FRAMES} frames)")
    left = np.full((t_len, N_LM, 3), np.nan, dtype=np.float32)
    right = np.full((t_len, N_LM, 3), np.nan, dtype=np.float32)
    pose = np.full((t_len, N_POSE, 3), np.nan, dtype=np.float32)
    for t, f in enumerate(frames):
        for arr, key, n in ((left, "l", N_LM), (right, "r", N_LM), (pose, "p", N_POSE)):
            v = f.get(key)
            if v is not None and len(v) == n * 3:
                arr[t] = np.asarray(v, dtype=np.float32).reshape(n, 3)
    return left, right, pose


def present_mask(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    return ~np.isnan(left[:, 0, 0]) | ~np.isnan(right[:, 0, 0])


def trim(left, right, pose) -> Arrays:
    """Cut the sequence to the span in which at least one hand is visible."""
    pm = present_mask(left, right)
    if pm.sum() < config.MIN_PRESENT_FRAMES:
        raise ValueError("no hands detected in this sequence")
    idx = np.flatnonzero(pm)
    s, e = idx[0], idx[-1] + 1
    return left[s:e], right[s:e], pose[s:e]


def _fill_time(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate NaN frames along time. Returns (filled, observed_mask)."""
    t_len = a.shape[0]
    flat = a.reshape(t_len, -1).astype(np.float32, copy=True)
    ok = ~np.isnan(flat[:, 0])
    if ok.sum() == 0:
        return np.zeros_like(a), ok
    idx = np.arange(t_len)
    for j in range(flat.shape[1]):
        flat[:, j] = np.interp(idx, idx[ok], flat[ok, j])
    return flat.reshape(a.shape), ok


def _reference(pose_f: np.ndarray, pose_ok: np.ndarray, left_f, right_f, lok, rok):
    """Origin (2,) and scale (float) used to normalise the whole sequence."""
    if pose_ok.mean() >= 0.5:
        sh_l = pose_f[pose_ok, POSE_LSH, :2]
        sh_r = pose_f[pose_ok, POSE_RSH, :2]
        origin = np.median((sh_l + sh_r) / 2.0, axis=0)
        scale = float(np.median(np.linalg.norm(sh_l - sh_r, axis=1)))
        if scale > 0.05:
            return origin, scale, True
    # Fallback without a body reference: use the hands themselves.
    pts, sizes = [], []
    for h, ok in ((left_f, lok), (right_f, rok)):
        if ok.any():
            pts.append(h[ok, 0, :2])
            sizes.append(np.linalg.norm(h[ok, 0, :] - h[ok, MID_MCP, :], axis=1))
    origin = np.median(np.concatenate(pts, axis=0), axis=0)
    scale = float(np.median(np.concatenate(sizes))) * 4.0
    return origin, max(scale, 0.05), False


def frame_features(arrays: Arrays) -> np.ndarray:
    """Per-frame features for a (trimmed) sequence -> [T, F]."""
    left, right, pose = arrays
    left_f, lok = _fill_time(left)
    right_f, rok = _fill_time(right)
    pose_f, pok = _fill_time(pose)
    origin, scale, has_pose = _reference(pose_f, pok, left_f, right_f, lok, rok)
    t_len = left_f.shape[0]

    if has_pose:
        nose = pose_f[:, POSE_NOSE, :2]
    else:
        nose = np.tile(origin, (t_len, 1))

    feats = []
    for hand, ok in ((left_f, lok), (right_f, rok)):
        wrist = hand[:, 0, :]
        size = np.linalg.norm(wrist - hand[:, MID_MCP, :], axis=1, keepdims=True)
        size = np.maximum(size, EPS)
        shape = ((hand - wrist[:, None, :]) / size[:, :, None]).reshape(t_len, -1)
        pos_body = (wrist[:, :2] - origin) / scale
        pos_nose = (wrist[:, :2] - nose) / scale
        presence = ok.astype(np.float32)[:, None]
        block = np.concatenate([shape, pos_body, pos_nose, presence], axis=1)
        block = block * presence  # zero everything for frames where the hand is absent
        feats.append(block)
    return np.concatenate(feats, axis=1).astype(np.float32)


def resample(x: np.ndarray, steps: int) -> np.ndarray:
    """Linear resample along time to a fixed number of steps."""
    t_len = x.shape[0]
    if t_len == 1:
        return np.repeat(x, steps, axis=0)
    src = np.linspace(0.0, 1.0, t_len)
    dst = np.linspace(0.0, 1.0, steps)
    out = np.empty((steps, x.shape[1]), dtype=np.float32)
    for j in range(x.shape[1]):
        out[:, j] = np.interp(dst, src, x[:, j])
    return out


def mirror_arrays(arrays: Arrays) -> Arrays:
    """Flip the whole scene horizontally and swap left/right (hands and pose pairs)."""
    left, right, pose = (a.copy() for a in arrays)
    allx = np.concatenate([a[..., 0].ravel() for a in (left, right, pose)])
    cx = np.nanmean(allx)
    for a in (left, right, pose):
        a[..., 0] = 2 * cx - a[..., 0]
    return right, left, pose[:, [0, 2, 1, 4, 3, 6, 5], :]


def _path_length(hand: np.ndarray, size: float) -> float:
    w = hand[:, 0, :2]
    ok = ~np.isnan(w[:, 0])
    w = w[ok]
    if len(w) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(w, axis=0), axis=1).sum() / size)


def dominant_side(arrays: Arrays) -> str | None:
    """'l' or 'r' when one hand clearly leads (only one visible, or it moves much more); else None."""
    left, right, _ = arrays
    lp, rp = (~np.isnan(left[:, 0, 0])).sum(), (~np.isnan(right[:, 0, 0])).sum()
    if lp == 0 and rp == 0:
        return None
    if rp == 0 or lp == 0:
        return "l" if rp == 0 else "r"
    if min(lp, rp) < 0.4 * max(lp, rp):                   # one hand only briefly visible
        return "l" if lp > rp else "r"
    sizes = [np.nanmedian(np.linalg.norm(h[:, 0, :] - h[:, MID_MCP, :], axis=1)) for h in (left, right)]
    size = float(np.nanmean(sizes)) or 1.0
    ml, mr = _path_length(left, size), _path_length(right, size)
    if ml > 1.6 * mr + 0.5:
        return "l"
    if mr > 1.6 * ml + 0.5:
        return "r"
    return None


def canonicalize(arrays: Arrays) -> Arrays:
    """Make every signer look right-handed: a left-dominant sign is mirrored, so the same sign
    performed by a left-handed signer matches recordings made by right-handed ones."""
    return mirror_arrays(arrays) if dominant_side(arrays) == "l" else arrays


HAND_BLOCK = 21 * 3 + 2 + 2 + 1      # shape, wrist vs shoulders, wrist vs nose, presence (per hand, per step)
FEATURE_SETS = ("v1", "v2")
EXTRA_V2 = 2 + 2 + 3                  # wrist velocity of each hand, right-left wrist vector + both-hands flag


def vector_length(feature_set: str | None = None, steps: int | None = None) -> int:
    """Length of the flat feature vector for a feature set (v1: 24 x 136 = 3,264; v2: 24 x 143 = 3,432)."""
    per_step = 2 * HAND_BLOCK + (EXTRA_V2 if (feature_set or config.FEATURE_SET) == "v2" else 0)
    return (steps or config.RESAMPLE_STEPS) * per_step


def motion_and_relation(seq: np.ndarray) -> np.ndarray:
    """v2 extras per resampled step: wrist velocity of each hand (body units per step) and the
    right-minus-left wrist vector with a both-hands flag. Zero where a hand is absent."""
    blocks = []
    pos, pres = [], []
    for h in range(2):
        b = seq[:, h * HAND_BLOCK:(h + 1) * HAND_BLOCK]
        p, ok = b[:, 63:65], b[:, -1:]
        vel = np.diff(p, axis=0, prepend=p[:1]) * ok * np.vstack([ok[:1], ok[:-1]])  # both ends of the step seen
        blocks.append(vel)
        pos.append(p); pres.append(ok)
    both = pres[0] * pres[1]
    blocks += [(pos[1] - pos[0]) * both, both]
    return np.concatenate(blocks, axis=1).astype(np.float32)


def sequence_to_vector(arrays: Arrays, steps: int | None = None, feature_set: str | None = None) -> np.ndarray:
    """Full pipeline from raw arrays to a flat feature vector."""
    steps = steps or config.RESAMPLE_STEPS
    feature_set = feature_set or config.FEATURE_SET
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {feature_set!r}")
    trimmed = trim(*arrays)
    if config.CANONICAL_HANDEDNESS:
        trimmed = canonicalize(trimmed)
    seq = resample(frame_features(trimmed), steps)
    if feature_set == "v2":
        seq = np.concatenate([seq, motion_and_relation(seq)], axis=1)
    return seq.reshape(-1)


def frames_to_vector(frames: list[dict], feature_set: str | None = None) -> np.ndarray:
    return sequence_to_vector(parse_frames(frames), feature_set=feature_set)


def without_pose(frames: list[dict]) -> list[dict]:
    """The same frames with the body pose removed (hand-centred normalisation, as for photos without a body)."""
    return [{k: v for k, v in f.items() if k != "p"} for f in frames]
