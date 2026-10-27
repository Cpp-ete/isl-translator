# What the classifier sees - the feature vector

Code: `backend/features.py` (line numbers as of release 2.2). One sign = one landmark sequence from the browser
(`frontend/js/tracker.js`) or the importer (`scripts/import_videos.py`), in the same wire format.

## Input per frame
| Key | Content | Source |
|---|---|---|
| `l`, `r` | 21 hand landmarks x (x, y, z) for the signer's left / right hand | MediaPipe Hand Landmarker |
| `p` | 7 body points x (x, y, z): nose, left/right shoulder, elbow, wrist | MediaPipe Pose Landmarker (lite) |

x and z are multiplied by the image aspect ratio, so x and y are in the same units (image heights)
(`tracker.js` `_build`, `import_videos.py` `build_frame`). The image is **not** mirrored for tracking (the
preview is mirrored only with CSS). Left/right hand: the hand nearest to the pose model's left/right wrist;
MediaPipe's own Left/Right label is only the fallback (`handassign.js`, `build_frame`).

## Pipeline
1. **Frames** (`trim`, l.52): only the span from the first to the last frame with a visible hand.
2. **Handedness** (`canonicalize`, l.176): if one hand clearly leads (only one visible, or it moves 1.6x more),
   a left-dominant sign is mirrored (x flipped, hands and pose pairs swapped) so every signer looks
   right-handed. Two-handed symmetric signs are left as they are.
3. **Origin and scale** (`_reference`, l.75):
   - when a body pose is present in at least half the frames: origin = median mid-point of the shoulders,
     scale = median shoulder width (**body-relative**, l.77-83);
   - otherwise: origin = median of the hand points, scale = 4 x median hand size (**hand-centred**, l.84-92).
4. **Per frame, per hand** (`frame_features`, l.95-121), 68 numbers:
   - hand shape: the 21 points minus the wrist, divided by the hand size (wrist to middle-finger base), 63;
   - wrist position relative to the origin / scale (body position), 2;
   - wrist position relative to the nose / scale (face distance), 2;
   - presence flag, 1. All 68 numbers are zero in frames where that hand was not detected (l.119).
5. **Time** (`resample`, l.124): linear resampling to 24 steps, whatever the sign's length.
6. **v2 only** (`motion_and_relation`): per step, the wrist velocity of each hand (4) and the right-minus-left
   wrist vector with a both-hands flag (3). Vector: 24 x 143 = 3,432 numbers (v1: 24 x 136 = 3,264).

## Audit (release 2.1 -> 2.2)
| Requirement | Status in 2.1 |
|---|---|
| (a) Body-relative position, shoulder-centred, shoulder-width scaled | **Present** when a body is visible. **Missing** for 76% of the letter photos and 52% of the digit photos (no body detected): those fall back to hand-centred normalisation, while the live camera always has a body - a train/live mismatch for Fingerspell mode |
| (b) Hand shape relative to the wrist, scaled by hand size | Present |
| (c) Motion | Implicit only (24 positions over time); explicit wrist velocity added as option v2 |
| (c) Hand-to-hand distance | Missing; added as option v2 |
| (c) Hand-to-face / hand-to-chest | Present: wrist vs nose and wrist vs shoulder mid-point |

Invariance tests: `tests/test_lab10_properties.py` TC-40/TC-54 (moving or scaling the whole scene changes
nothing), TC-53 (moving only the hands on the body changes the features), TC-55 (without a body, location is
lost - the documented fallback), TC-41 (mirrored left-handed signing gives the same features).

The measured effect of each finding and the decisions taken are in `reports/audit/AUDIT.md`.
