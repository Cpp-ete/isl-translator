# Model card - ISL isolated-sign classifier (app version 2.1.0, trained 2026-10-26)

## What it is
A classifier that maps a landmark sequence (21 hand points per hand + 7 upper-body points, produced in the browser
by Google MediaPipe) to one of **106 isolated Indian Sign Language signs**: 71 words/phrases (greetings, pronouns,
days and time, 33 adjectives) used in **Words & sentences** mode, and 35 fingerspelling shapes (letters A-Z,
digits 1-9) used only in **Fingerspell** mode (the app never answers a moving word sign with a letter or digit).
Pipeline: trim to the frames with a hand, mirror left-dominant signing, normalise to the shoulders, resample to 24
steps, 3,264 features -> standard scaling -> **temporal 1D-CNN** (3 convolution layers over time, width 128,
average + max pooling, 25 epochs; `backend/seqnet.py`, needs PyTorch CPU), plus a nearest-neighbour **novelty**
score used to reject inputs unlike anything taught. The trainer picked the CNN by 3-fold cross-validation over
SVM, logistic regression and CNN. Training took 29 minutes on a laptop CPU (including model selection).
A grammar layer (`backend/translator.py`) turns the recognised sign sequence into English.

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
| INCLUDE Greetings, Pronouns, Days_and_Time, 12 clips per sign | 456 | 38 | CC BY 4.0 (Sridhar et al., ACM MM 2020) |
| INCLUDE Adjectives, 6 clips per sign (4 for Nice) | 196 | 33 | CC BY 4.0 |
| Kaggle ISL letters/digits photos, 16 per sign | 560 | 35 | **unknown - check before commercial use** |

No signer identities are known for either source. Augmentation: 10 synthetic variants per clip (scale, tilt,
position, speed, jitter, dropped detections).

## Evaluation (EVAL_REPORT.md, reports/eval.json - `python scripts/evaluate.py --model cnn --apply`, 2026-10-26)
5-fold held-out evaluation with the same model type and settings as the app (augmentation x6 in the evaluation,
x10 in the app); 98 signs evaluated, 7 kept out of training as an out-of-vocabulary set.

| Held-out split | Clips | Top-1 | Top-3 | Macro-F1 |
|---|---:|---:|---:|---:|
| INCLUDE, **whole recording sessions held out** (proxy for new signers) | 618 | **54.7%** | 73.3% | 0.527 |
| Kaggle photos, split per photo (optimistic: near-duplicates) | 512 | 96.1% | 97.3% | 0.970 |
| All | 1,130 | 73.5% | 84.2% | 0.667 |

For comparison, the in-app 3-fold CV that splits *by clip* reports 92.2% (macro-F1 0.909) - repetitions from one
session then sit on both sides. **The session split is the number to keep in mind for new users**, and even it is
optimistic because the same person may appear in several sessions. Release 2.0 (73 signs, SVM): 43.4% / 62.7%.

Strongest signs on held-out sessions (F1): Quiet, Sad, Sick, Weak 1.00; Good afternoon 0.96; We 0.92; She, Month
0.91; Monday 0.89; Good night 0.85; Rich 0.83; Cold 0.80 - these are offered in the app's **Demo words** panel.
Weakest (F1 0.00-0.22): Deaf, Evening, Good, Second, Thursday, Tomorrow, Old, Night, Fast, Sunday, Minute, Healthy.
Frequent confusions: Thursday -> Old, Minute -> Fast, Evening -> Good evening, Healthy -> How are you,
Afternoon <-> Hello, Hour -> Time, Night -> Morning, You -> I.

### Confidence states (thresholds stored in data/models/thresholds.json, used by the UI)
Recalibrated for this model; calibrated on half of the held-out in-vocabulary predictions, reported on the other:

| Input | Confident | Uncertain (shown with ?, not spoken) | Not understood |
|---|---:|---:|---:|
| In-vocabulary signs (565) | 51.2%, of which 95.2% right | 44.8%, of which 50.6% right | 4.1% (false rejects; target < 5%) |
| Signs never trained (78) | **6.4%** (silent errors) | 69.2% | 24.4% |
| Random hand motions (150) | 0% | 31.3% | 68.7% |

### Why the CNN replaced the SVM
In release 2.0 a small CNN already beat the SVM on held-out sessions (52.2% vs 35.3% top-1, same folds) but was
not adopted without a signer split and recalibrated thresholds. In 2.1 the trainer's own model selection chose it
(cross-validation 92.2% vs SVM 77.9%), it was evaluated held-out by session (above) and the confidence thresholds
were recalibrated for it. A signer split is still not possible: neither dataset labels signers.

## Known failure modes
- New signers / new recording conditions: large accuracy drop (54.7% top-1 held-out by session, vs 92.2% by clip).
- Signs that share a handshape or location: You/I (pointing), Evening/Good evening, Night/Morning, Hour/Time,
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
