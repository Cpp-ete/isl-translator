"""EXPERIMENTAL, UNVERIFIED data loaders for continuous / large-vocabulary ISL data.

Nothing here downloads data. See research/continuous/README.md for where CISLR and iSign are published.
The exact file layouts of those releases were NOT available while this was written, so each loader works on a
simple, documented intermediate form you create once from the release:

  manifest.csv   one row per clip:  id,text            (iSign: an English sentence; CISLR: a word)
  poses/<id>.npy landmark array [T, 75, 3] = 33 pose + 21 left hand + 21 right hand points (MediaPipe
                 Holistic order, x/y normalised to the frame), or [T, 543, 3] with the 468 face points too
  or poses/<id>.json  frames in this app's own wire format ({"l", "r", "p"} per frame)

`to_wire_frames` converts the Holistic layout to this app's format, so the same feature pipeline is used.
If a release ships another layout (for example .pose files from the pose-format library), write a small
converter to one of the two forms above; check the dataset's licence before converting or sharing anything.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

POSE_IDX = [0, 11, 12, 13, 14, 15, 16]           # same 7 body points the app uses


def to_wire_frames(arr: np.ndarray, aspect: float = 16 / 9) -> list[dict]:
    """[T, 75|543, 3] MediaPipe Holistic landmarks -> this app's frames. Missing hands are all-zero/NaN rows."""
    if arr.ndim != 3 or arr.shape[1] not in (75, 543) or arr.shape[2] < 3:
        raise ValueError(f"expected [T, 75 or 543, 3] landmarks, got {arr.shape}")
    pose, lh, rh = arr[:, :33], arr[:, 33:54], arr[:, 54:75]
    if arr.shape[1] == 543:                                    # pose, face(468), left hand, right hand
        pose, lh, rh = arr[:, :33], arr[:, 501:522], arr[:, 522:543]
    scale = np.array([aspect, 1.0, aspect], dtype=np.float32)

    def flat(pts):
        if not np.isfinite(pts).all() or not np.abs(pts).sum():
            return None
        return [round(float(v), 4) for v in (pts[:, :3] * scale).ravel()]

    out = []
    for t in range(len(arr)):
        f = {"l": flat(lh[t]), "r": flat(rh[t]), "p": flat(pose[t, POSE_IDX])}
        out.append({k: v for k, v in f.items() if v})
    return out


class ManifestDataset:
    """Clips listed in manifest.csv with their landmarks in poses/. Yields (id, text, frames)."""

    def __init__(self, root: Path, manifest: str = "manifest.csv", text_col: str = "text", id_col: str = "id"):
        self.root = Path(root)
        with open(self.root / manifest, newline="", encoding="utf-8") as f:
            self.rows = [(r[id_col], r[text_col]) for r in csv.DictReader(f)]

    def __len__(self) -> int:
        return len(self.rows)

    def frames(self, cid: str) -> list[dict]:
        npy, js = self.root / "poses" / f"{cid}.npy", self.root / "poses" / f"{cid}.json"
        if npy.exists():
            return to_wire_frames(np.load(npy))
        if js.exists():
            return json.loads(js.read_text(encoding="utf-8"))
        raise FileNotFoundError(f"no landmarks for {cid} in {self.root / 'poses'}")

    def __iter__(self):
        for cid, text in self.rows:
            yield cid, text, self.frames(cid)


class Vocabulary:
    """Gloss <-> id (0 is the CTC blank). iSign gives English sentences, not glosses: as a first step the
    lower-cased words are used as targets, which is a known simplification (ISL word order differs)."""

    def __init__(self, texts):
        words = sorted({w for t in texts for w in self.tokens(t)})
        self.itos = ["<blank>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @staticmethod
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9']+", text.lower())

    def encode(self, text: str) -> list[int]:
        return [self.stoi[w] for w in self.tokens(text) if w in self.stoi]

    def decode(self, ids) -> str:
        return " ".join(self.itos[i] for i in ids)


def pseudo_sentences(samples: list[tuple[str, list[dict]]], n: int, rng, length=(2, 5), gap: int = 6):
    """Concatenate isolated-sign clips (label, frames) into pseudo-sentences with short rests between,
    e.g. to pre-train or smoke-test a CTC model before real continuous data is available. Real sentences
    have co-articulation that this does not reproduce."""
    out = []
    for _ in range(n):
        k = int(rng.integers(length[0], length[1] + 1))
        frames, labels = [], []
        for _ in range(k):
            label, fr = samples[int(rng.integers(len(samples)))]
            rest = fr[0].get("p")
            frames += fr + [{"p": rest} if rest else {}] * gap
            labels.append(label)
        out.append((labels, frames))
    return out
