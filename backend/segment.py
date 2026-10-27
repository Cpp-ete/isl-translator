"""Python port of the browser's sign segmenter (frontend/js/segmenter.js), used to make training match live use.

The live app never sends a whole clip: it sends the frames from "a hand raised above the raise line for 3 frames"
(plus a short pre-roll) to "hands lowered for 0.45 s" (or held still for 0.9 s). Training clips from datasets
include the hands coming up and going down, so a model trained on them sees each sign stretched differently in
time than the live app produces (measured: live segments are a median 52% of the clip). ``live_cut`` gives the
frames the browser would send for a recorded clip, so the trainer can learn from exactly that.

Keep this file in step with segmenter.js; tests/test_segment_parity.py runs both on the same clips.
"""
from __future__ import annotations

import math

DEFAULTS = {
    "startFrames": 3, "endGapMs": 450, "minMs": 300, "maxMs": 7000, "preRollFrames": 4, "minHandFrames": 5,
    "raiseLine": 0.6, "stillMs": 900, "stillMove": 0.30,
}
SIG = (0, 4, 8, 12, 16, 20)                 # wrist + five fingertips


def _hand_size(a) -> float:
    return max(0.03, math.hypot(a[27] - a[0], a[28] - a[1]))


def _sig(a):
    return [(a[i * 3], a[i * 3 + 1]) for i in SIG]


def annotate(f: dict, raise_line: float = DEFAULTS["raiseLine"]) -> dict:
    """Same rule as annotateFrame(): a frame is "raised" when a wrist is above the shoulder line + raise_line x
    shoulder width (y grows downwards); without a usable body pose any visible hand counts as raised."""
    l, r, p = f.get("l"), f.get("r"), f.get("p")
    has_hand = bool(l or r)
    raised = has_hand
    if has_hand and p and len(p) == 21:
        ly, ry = p[4], p[7]
        sw = math.hypot(p[3] - p[6], p[4] - p[7])
        if sw > 0.05:
            limit = (ly + ry) / 2 + raise_line * sw
            ys = ([l[1]] if l else []) + ([r[1]] if r else [])
            raised = any(y < limit for y in ys)
    return {**f, "hasHand": has_hand, "raised": raised}


class Segmenter:
    def __init__(self, **opts):
        self.o = {**DEFAULTS, **opts}
        self.reset()

    def reset(self) -> None:
        self.state, self.ring, self.buf, self.streak, self.blocked = "idle", [], [], 0, False
        self.start_t = self.last_raised_t = 0.0
        self.still = None

    def push(self, f: dict):
        """Feed one annotated frame (keys t, l, r, p, hasHand, raised). Returns None, ("start",),
        ("end", frames) or ("discard",)."""
        o = self.o
        if self.state == "idle":
            if self.blocked:
                if not f["raised"]:
                    self.blocked, self.streak, self.ring, self.still = False, 0, [], None
                return None
            self.ring.append(f)
            if len(self.ring) > o["preRollFrames"] + o["startFrames"]:
                self.ring.pop(0)
            self.streak = self.streak + 1 if f["raised"] else 0
            if self.streak >= o["startFrames"]:
                self.state, self.buf, self.ring = "active", self.ring[:], []
                self.start_t, self.last_raised_t, self.still = self.buf[0]["t"], f["t"], None
                return ("start",)
            return None
        self.buf.append(f)
        if f["raised"]:
            self.last_raised_t = f["t"]
        if f["t"] - self.last_raised_t >= o["endGapMs"]:
            return self._finish(False)
        if self._motion(f) >= o["stillMs"]:
            return self._finish(False, self.still["t"] + 300, by_still=True)
        if f["t"] - self.start_t >= o["maxMs"]:
            return self._finish(True)
        return None

    def _motion(self, f: dict) -> float:
        if not f["hasHand"]:
            self.still = None
            return 0.0
        cur = {"l": _sig(f["l"]) if f.get("l") else None, "r": _sig(f["r"]) if f.get("r") else None}
        size = max(_hand_size(f["l"]) if f.get("l") else 0.0, _hand_size(f["r"]) if f.get("r") else 0.0)
        ref = self.still
        limit = self.o["stillMove"] * (ref["size"] if ref else size)
        moved = ref is not None and (
            bool(cur["l"]) != bool(ref["l"]) or bool(cur["r"]) != bool(ref["r"])
            or any(cur[k] and any(math.hypot(p[0] - q[0], p[1] - q[1]) > limit for p, q in zip(cur[k], ref[k]))
                   for k in ("l", "r")))
        if ref is None or moved:
            self.still = {"t": f["t"], **cur, "size": size}
            return 0.0
        return f["t"] - ref["t"]

    def _finish(self, forced: bool, cut: float | None = None, by_still: bool = False):
        o = self.o
        cut_t = cut if cut is not None else self.last_raised_t + 150
        frames = [x for x in self.buf if x["t"] <= cut_t]
        hand_frames = sum(1 for x in frames if x["hasHand"])
        duration = (min(cut, self.last_raised_t) if cut else self.last_raised_t) - self.start_t
        self.state, self.buf, self.ring, self.streak = "idle", [], [], 0
        self.blocked = forced or by_still
        self.still = None
        if hand_frames < o["minHandFrames"] or duration < o["minMs"]:
            return ("discard",)
        return ("end", frames)


def segments(frames: list[dict], fps: float = 30.0, raise_line: float = DEFAULTS["raiseLine"]) -> list[tuple[int, int]]:
    """(first, last) frame indices of every sign the live app would cut from this clip, as if the signer lowered
    the hands for 0.75 s after it (same driver as scripts/parity/segment_samples.mjs)."""
    seg = Segmenter(raiseLine=raise_line)
    last_pose = next((f.get("p") for f in reversed(frames) if f.get("p")), None)
    tail = [{"l": None, "r": None, "p": last_pose}] * round(fps * 0.75)
    out = []
    for i, f in enumerate(list(frames) + tail):
        fr = annotate({"l": f.get("l"), "r": f.get("r"), "p": f.get("p"), "t": 1000 + i * 1000 / fps, "i": i}, raise_line)
        ev = seg.push(fr)
        if ev and ev[0] == "end":
            idx = [x["i"] for x in ev[1] if x["i"] < len(frames)]
            if idx:
                out.append((min(idx), max(idx)))
    return out


def live_cut(frames: list[dict], fps: float = 30.0, raise_line: float = DEFAULTS["raiseLine"]) -> list[dict] | None:
    """The frames the live app would send for this clip (its longest sign), or None if it would send nothing."""
    segs = segments(frames, fps, raise_line)
    if not segs:
        return None
    a, b = max(segs, key=lambda s: s[1] - s[0])
    return frames[a:b + 1]
