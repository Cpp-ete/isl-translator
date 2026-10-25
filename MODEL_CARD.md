# Model card - ISL isolated-sign classifier (app version 2.0.2; model unchanged since 2.0.0)

## What it is
A small classifier that maps a landmark sequence (21 hand points per hand + 7 upper-body points, produced in the
browser by Google MediaPipe) to one of **73 isolated Indian Sign Language signs**: 38 words/phrases (greetings,
pronouns, days and time) and 35 fingerspelling shapes (letters A-Z, digits 1-9). Pipeline: trim to the frames
with a hand, mirror left-dominant signing, normalise to the shoulders, resample to 24 steps, 3,264 features ->
standard scaling -> PCA (64) -> **SVM (RBF)** with probability outputs, plus a nearest-neighbour **novelty**
score used to reject inputs unlike anything taught. Trained in about 4-5 minutes on a laptop CPU.

## Intended use
- An **assistive aid** for short, routine exchanges (greetings, days, times) between a Deaf ISL signer and a
  hearing person, with a human in the loop who can repeat, correct or switch to writing.
- Teaching/demonstrating sign recognition; collecting consented landmark data for better models.

## Not intended for
Medical, legal, police, exam, emergency or financial communication; replacing a qualified interpreter;
recognising signs outside the Vocabulary tab; continuous (sentence-level) signing; judging anyone's signing.

## Training data (see DATA_CARD.md, DATASET_REPORT.md)
| Source | Clips | Signs | Licence |
|---|---:|---:|---|
| INCLUDE (Greetings, Pronouns, Days_and_Time), 12 clips per sign | 456 | 38 | CC BY 4.0 (Sridhar et al., ACM MM 2020) |
| Kaggle ISL letters/digits photos, 16 per sign | 560 | 35 | **unknown - check before commercial use** |

No signer identities are known for either source. Augmentation: 10 synthetic variants per clip (scale, tilt,
position, speed, jitter, dropped detections).

## Evaluation (EVAL_REPORT.md, reports/eval.json - `python scripts/evaluate.py`, 2026-10-25)
5-fold held-out evaluation; 66 signs evaluated, 7 kept out of training as an out-of-vocabulary set.

| Held-out split | Clips | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|---:|
| INCLUDE, **whole recording sessions held out** (proxy for new signers) | 408 | **43.4%** | 62.7% | 0.425 |
| Kaggle photos, split per photo (optimistic: near-duplicates) | 512 | 95.3% | 96.7% | 0.956 |
| All | 920 | 72.3% | 81.6% | 0.680 |

For comparison, the in-app 3-fold CV that splits *by clip* reports 84.8% - repetitions by the same signer then sit
on both sides. **The session split is the number to keep in mind for new users**, and even it is optimistic
because the same person may appear in several sessions.

Weakest signs on the held-out sessions include Evening, Friday, Saturday, Second (F1 0.00), Tomorrow, Minute,
Night, She, Good night, Good evening. Frequent confusions: He -> She, Friday -> Hello, You -> Minute,
Hour -> Time, the four "Good ..." greetings with each other.

### Confidence states (thresholds stored in data/models/thresholds.json, used by the UI)
Calibrated on half of the held-out in-vocabulary predictions, reported on the other half:

| Input | Confident | Uncertain (shown with ?, not spoken) | Not understood |
|---|---:|---:|---:|
| In-vocabulary signs (460) | 57.0%, of which 94.3% right | 40.7%, of which 42.2% right | 2.4% (false rejects; target < 5%) |
| Signs never trained (96) | **18.8%** (silent errors) | 76.0% | 5.2% |
| Random hand motions (150) | 1.3% | 67.3% | 31.3% |

So the calibrated system almost never rejects a real sign, but it **does not reliably recognise that a sign is
unknown**: most unknown signs are shown as uncertain, and about 1 in 5 is shown as a confident wrong word.
The uncalibrated defaults reject far more unknown signs (36.5%) at the cost of rejecting 28.3% of real ones.
Settings in the Translate tab let a pilot team trade one for the other.

### Baseline vs. a small sequence model
Same 5 folds, same augmentation (x3, reduced for this laptop's memory), CPU only (`--compare cnn`):

| Model | Held-out sessions top-1 / top-3 | Photos top-1 | Train s/fold |
|---|---|---:|---:|
| SVM (this model) | 35.3% / 60.1% | 95.5% | 12.7 |
| 1D-CNN (2 conv layers, width 32, 15 epochs) | **52.2% / 74.8%** | 95.3% | 21.2 |

A first run on 3 of the 5 folds gave the same picture (41.9% vs 55.8%). **Decision: the app keeps the SVM for
now.** The adoption rule was a clear win on a held-out *signer* split, and no signer split exists yet (neither
dataset labels signers; this is the recording-session proxy). Switching would also add PyTorch as an app
dependency and needs the novelty score and confidence thresholds re-calibrated for the new model. The CNN is
the first thing to re-test once consented recording sessions provide signer IDs.

## Known failure modes
- New signers / new recording conditions: large accuracy drop (43% top-1 held-out by session).
- Signs that share a handshape or location: He/She/You/I (pointing), Good morning/afternoon/evening/night, the
  days of the week.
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
