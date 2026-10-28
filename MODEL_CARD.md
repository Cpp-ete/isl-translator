# Model card - ISL isolated-sign classifier (app version 2.2.1, trained 2026-10-28)

## What it is
A classifier that maps a landmark sequence (21 hand points per hand + 7 upper-body points, produced in the browser
by Google MediaPipe) to one of **106 isolated Indian Sign Language signs**: 71 words/phrases (greetings, pronouns,
days and time, 33 adjectives) used in **Words & sentences** mode, and 35 fingerspelling shapes (letters A-Z,
digits 1-9) used only in **Fingerspell** mode (the app never answers a moving word sign with a letter or digit).
Pipeline (FEATURES.md): trim to the frames with a hand, mirror left-dominant signing, normalise to the shoulders,
resample to 24 steps, **feature set v2** (hand shape, wrist position relative to shoulders and nose, wrist
velocity, right-left wrist vector; 3,432 features) -> standard scaling -> **temporal 1D-CNN** (3 convolution layers
over time, width 128, average + max pooling, 25 epochs; `backend/seqnet.py`, PyTorch CPU), plus a nearest-neighbour
**novelty** score used to reject inputs unlike anything taught. The trainer picked the CNN by cross-validation over
SVM, logistic regression and CNN. A grammar layer (`backend/translator.py`) turns the recognised signs into English.

**Training matches live use (2.2):** each word/phrase recording is used whole *and* as exactly the part the live
app sends (the browser segmenter's cut, `backend/segment.py`); letters/digits are learned and recognised without
the body pose, because most letter photos have none. Why: reports/audit/AUDIT.md.

## Intended use
- An **assistive aid** for short, routine exchanges (greetings, days, times, simple descriptions) between a Deaf
  ISL signer and a hearing person, with a human in the loop who can repeat, correct or switch to writing.
- Teaching/demonstrating sign recognition; collecting consented landmark data for better models.

## Not intended for
Medical, legal, police, exam, emergency or financial communication; replacing a qualified interpreter;
recognising signs outside the Vocabulary tab; natural continuous signing (signs must be made one at a time);
judging anyone's signing.

## Training data (see DATA_CARD.md, DATASET_REPORT.md)
| Source | Clips | Signs | Licence |
|---|---:|---:|---|
| INCLUDE Greetings, Pronouns, Days_and_Time, 12 clips per sign (21 for How are you, Good morning, Good evening, It; 14 for Minute, Morning) | 496 | 38 | CC BY 4.0 (Sridhar et al., ACM MM 2020) |
| INCLUDE Adjectives, 6 clips per sign (4 for Nice; 21 for Good, Fast, Old, Healthy) | 256 | 33 | CC BY 4.0 |
| Kaggle ISL letters/digits photos, 16 per sign | 560 | 35 | **unknown - check before commercial use** |

No signer identities are known for either source. Augmentation: 10 synthetic variants per clip (scale, tilt,
position, speed, jitter, dropped detections).

## Evaluation (EVAL_REPORT.md, reports/eval.json - `python scripts/evaluate.py --live --model cnn`, 2026-10-28)
5-fold held-out evaluation **as the app is used**: trained like the app's trainer, tested on what the live app sends
(the segmenter's cut; a clip it never cuts counts as an error - 44 of 752), each input compared only with the signs
its mode allows. Folds are grouped by recording session; 98 signs evaluated, 7 kept out as unknown signs.

| Held-out split | Clips | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|---:|
| INCLUDE word signs, **whole recording sessions held out** (proxy for new signers) | 718 | **62.1%** | 82.6% | 0.651 |
| Letter/digit photos, split per photo (optimistic: near-duplicates) | 512 | 97.5% | 97.9% | 0.974 |
| All | 1,230 | 76.8% | 88.9% | 0.757 |

The same evaluation of the release 2.1 training gives 51.8% / 71.4% / 0.508 on the word signs; SVM, logistic
regression and MLP reach 37.5%, 39.6% and 42.6% after the fix (AUDIT.md section 3). The in-app cross-validation
(grouped by recording, 1,312 recordings) reports 94.3% (macro-F1 0.937) - optimistic, because clips of one session sit on both sides.
**The session split is the number to keep in mind for new users**; even it is optimistic, because the same
person may appear in several sessions.

Strongest word signs on held-out sessions (F1): Weak, Cheap 1.00; Rich, Pleased 0.92; Good night 0.91; Monday 0.88;
She, Cold 0.86; How are you 0.85; Thank you, Loud, He, Expensive 0.83 - the app's **Demo words** panel offers them.
Weakest (F1 0.00-0.41): Sunday, Second, Tomorrow, Good, Morning, Night, Year, Minute, Poor, Tuesday, Good evening.
Frequent confusions: Good <-> Good morning / Good evening (the phrases begin with the sign GOOD), Night -> Morning,
Healthy -> How are you, Minute -> Fast; Sunday, It and Today are often made below the raise line and never cut.

**Release 2.2.1 (more clips for weak signs):** 100 more INCLUDE clips for Good, Fast, Old, Healthy, How are you, Good
morning, Good evening, It, Minute and Morning. Same evaluation, before -> after (F1): Healthy 0.38 -> 0.81, How are
you 0.50 -> 0.85, Fast 0.29 -> 0.54, Old 0.38 -> 0.53, Thursday 0.42 -> 0.63; worse: Good morning 0.67 -> 0.50, Good
evening 0.58 -> 0.41, It 0.67 -> 0.53, Night 0.55 -> 0.35. Word signs overall: macro-F1 0.644 -> 0.651, top-3 82.0% ->
82.6%, top-1 63.3% -> 62.1% (the test set now holds 100 more clips of the hardest signs; not the same clips).

### Confidence states (thresholds stored in data/models/thresholds.json, used by the UI)
Recalibrated for this model; calibrated on half of the held-out in-vocabulary predictions, reported on the other:

| Input | Confident | Uncertain (shown with ?, not spoken) | Not understood |
|---|---:|---:|---:|
| In-vocabulary signs (593) | 64.1%, of which 93.7% right | 31.9%, of which 54.5% right | 4.0% (false rejects; target < 5%) |
| Signs never trained (78) | **50.0%** (silent errors; 2.1 training: 7.7%) | 35.9% | 14.1% |
| Random hand motions (150) | 0% | 14.7% | 85.3% |

The 2.2 training recognises taught signs far better and rejects random movement better, but shows a sign it was
never taught as a confident wrong word much more often. Keep a human in the loop.

## Known failure modes
- New signers / new recording conditions: large accuracy drop (62.1% top-1 for word signs held out by session).
- Signs that share a handshape or location: You/I (pointing), Good/Good morning/Good evening, Evening/Good evening, Night/Morning, Hour/Time,
  several days of the week (Thursday, Sunday) and adjectives with a similar motion (Old, Fast).
- Signs made low (waist height) are not segmented (94.1% of real clips cut correctly with the defaults).
- Unknown signs are often shown as an uncertain guess, sometimes as a confident wrong word.
- Letters and digits were trained on still photos only; moving fingerspelling is not modelled; no digit 0.
- Lighting, distance and camera angle unlike the datasets degrade tracking (use the camera-setup check).

## Safety measures in the app
Confidence states with calibrated cut-offs; uncertain signs never spoken by default; "Please repeat" always
available; persistent "assistive aid" footer; Vocabulary tab showing the limits; opt-in local failure log;
corrections ("Fix & learn"); consent and withdrawal for any recorded signer.

## Not measured
Accuracy with real webcams or phones, real users, signers outside these datasets, children, older signers,
different skin tones or lighting; behaviour in a real pilot. See LIMITATIONS.md.
