# Live-recognition audit (release 2.1 -> 2.2, 2026-10-27)

Complaint: recognition is not correct on the live camera. Suspected cause: hand-centred features.
Every number below comes from a command run for this audit; the JSON/log files are next to this file.

## 1. Causes found

### Cause 1 (main): training clips did not look like what the live app sends
Training clips (INCLUDE videos) run from the first to the last frame with a visible hand, including raising and
lowering the hands. The live app sends only what `frontend/js/segmenter.js` cuts: from a hand raised above the
raise line for 3 frames (+ 4 frames pre-roll) to the hands lowered for 0.45 s / held still for 0.9 s.

Evidence (`scripts/parity/segment_samples.mjs`, the browser's own segmenter, over all 652 word/phrase clips):
- live segment = median **52%** of the training clip (10th-90th percentile 37-66%); median 29 vs 57 frames.
  After resampling to 24 steps, a live sign is stretched about twice as much in time as the training examples;
- **37 of 652 clips (5.7%) are never cut at all** (hands never above the raise line): live, these signs are missed.

Effect on held-out recording sessions (`scripts/parity_eval.py`, 648 word/phrase clips, same grouped folds):

| Model | whole -> whole | whole -> **live** (2.1 in use) | live -> live | whole+live -> live |
|---|---:|---:|---:|---:|
| SVM top-1 | 13.1% | **1.8%** | 36.1% | - |
| CNN top-1 | 52.8% | **47.8%** | 61.7% | **62.6%** |
| CNN macro-F1 | 0.506 | 0.461 | 0.623 | 0.633 |

The deployed CNN is far more robust to the mismatch than an SVM, but it still loses accuracy, and the evaluation
used for release 2.1 (whole clips) did not show it.

### Cause 2: letter/digit photos are hand-centred, live fingerspelling is body-centred
`features.py` `_reference` (l.75-92) uses the shoulders as origin when a body pose is seen in at least half the
frames, otherwise the hands themselves. A body was detected in only **24% of the letter photos and 48% of the
digit photos**; the live camera always sees a body. Measured on the 170 photos that do have a body pose
(`scripts/letters_parity.py`, SVM, per-photo split - optimistic in absolute terms):

| Train -> test | top-1 | macro-F1 |
|---|---:|---:|
| as trained in 2.1 -> with body (live today) | 90.0% | 0.791 |
| body removed everywhere (the fix) | **95.3%** | **0.887** |

### Not a cause: the browser and the importer extract the same landmarks
Same 4 videos through both paths, identical pixels (`scripts/parity/browser_vs_python.py`): hands in 139/139,
122/122, 124/121 and 137/136 frames; left/right assignment within 2 frames; no mirroring difference (signer's
right wrist on the image's left in 100% of frames in both); mean landmark distance 0.0024-0.0033 image heights;
feature cosine 0.978-0.9997; the same top-1 in all 4. Remaining code differences (hand detection confidence 0.3
vs 0.5, importer resize to 640 px, fixed 25 fps vs the browser's live frame rate) did not change the outcome.
The browser's real-time frame rate was not measurable here (headless Chromium without a GPU ran the web models at
about 2 s per frame) - see UNVERIFIED.

### Features (FEATURES.md)
Body-relative position, hand shape relative to the wrist, and hand-to-face/chest distances exist (body-relative
whenever a body is visible). Explicit motion and hand-to-hand distance were missing; they are option **v2**.
Tests: TC-40/54 (moving or scaling the whole scene changes nothing), TC-53 (moving only the hands on the body
changes the features), TC-55 (without a body the features are hand-centred - documents cause 2).

## 2. Evaluation honesty
- Folds are grouped by recording session (runs of camera file numbers, global across signs): 8 sessions, every
  sign in 2-4 of them, no test clip without training clips of its sign; augmentation happens inside each fold's
  training set only. Letter/digit photos have no session information and are split per photo (optimistic).
- `scripts/evaluate.py --live` (new) evaluates the app as used: training like the app's trainer, test inputs as the
  live app sends them (a clip the segmenter never cuts counts as an error), each input compared only with the
  signs its mode allows (words vs fingerspelling).
- Class balance: 37 signs with 12 clips, 29 with 6 (adjectives), letters/digits 16; macro-F1 of the two word
  groups moved together (12-clip 0.510 -> 0.626, 6-clip 0.505 -> 0.667), so the small classes are not what moves
  the average.

## 3. All models, before / after, identical grouped folds (`evaluate.py --live`, `compare_all.sh`)
"before" = 2.1 training (whole clips, letters with body); "after" = whole + live-cut clips, letters without body.
Words = 618 held-out-session clips; letters = per-photo split.

| Model | Config | Words top-1 | Words top-3 | Words macro-F1 | Letters top-1 |
|---|---|---:|---:|---:|---:|
| SVM | before / after | 10.8% / 37.5% | 27.0% / 57.9% | 0.094 / 0.365 | 95.3% / 96.9% |
| Logistic regression | before / after | 17.0% / 39.6% | 33.8% / 61.2% | 0.152 / 0.394 | 94.1% / 96.1% |
| MLP | before / after | 18.3% / 42.6% | 35.6% / 63.6% | 0.156 / 0.429 | 95.5% / 96.9% |
| CNN | before / after | 51.8% / 61.3% | 71.4% / 81.4% | 0.508 / 0.620 | 96.7% / 97.1% |
| **CNN + v2 features** | after | **63.3%** | **82.0%** | **0.644** | **97.5%** |

Demo words, CNN, held-out-session F1 (before / after v1 / after v2): Hello 0.78/0.86/0.86, How are you
0.45/0.67/0.50, Pleased 0.77/0.88/0.81, Thank you 0.69/0.73/0.80, We 0.50/**0.45**/0.82, They 0.64/0.88/0.83,
Afternoon 0.67/0.67/0.70, Wednesday 0.60/0.63/0.80; Alright was in the unknown-sign set (not measured).

**Decision** (rule: keep a change only if held-out top-1 and macro-F1 improve and no demo word gets worse):
CNN + v2 + whole/live training + letters without body. "After" with v1 features was rejected because "We" got
worse. The CNN is better than SVM, logistic regression and MLP in every configuration.

## 4. Confidence states (recalibrated for the final configuration)
| | before (2.1 config) | after (2.2) |
|---|---:|---:|
| Real signs rejected (false-reject rate, target < 5%) | 2.6% | **5.5%** |
| Confident answers that are right | 97.2% | 98.0% |
| Unknown signs (78): rejected / uncertain / **confident** | 14 / 58 / **6** | 16 / 28 / **34** |
| Random hand motions (150): rejected / uncertain / confident | 87 / 63 / 0 | 136 / 14 / 0 |

Trade-off, stated plainly: the new model rejects random movement much better, but it more often shows a sign it
was never taught as a confident wrong word (34 of 78 vs 6 of 78), and its false-reject rate is slightly over the
5% target. Keep a human in the loop; the uncertain state and "Please repeat" remain.

## 5. UNVERIFIED
- Real webcam: nothing above was measured with a live camera or a real person. Run `tests/webcam_check.py`.
- Real signers: no recordings of signers outside the datasets exist in data/samples (all 1,212 samples are
  dataset clips), so the gap between dataset clips and the user's own takes could not be measured.
- The browser's real-time frame rate on the user's machine (fewer frames per sign is not modelled).
- Letters/digits: trained and tested on still photos; live fingerspelling sends ~0.4 s of a held handshape.
