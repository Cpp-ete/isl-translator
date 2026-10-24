# Dataset report

How the INCLUDE videos and the Kaggle letter/digit photos were brought into the app, and what came out.
Run on 2026-10-24 on Windows 11 (ARM64), Python 3.13.6 (x64 build, emulated), MediaPipe 1.1.1, OpenCV 5.0.
Every number below was produced by a command in this session; the commands are listed in README.md
("Importing the INCLUDE and Kaggle datasets").

## 1. What the downloads really contained

The datasets were **zip files**, not extracted folders (`Downloads\Greetings_1of2.zip` ...). Nothing in them
was changed; they were merged into new folders with `scripts/merge_parts.py`.

| Download | Layout inside | Files | Signs |
|---|---|---:|---:|
| Greetings_1of2.zip | `Greetings/<N. Sign>/<clip>.MOV` | 106 | 5 (Hello, How are you, Alright, Good Morning, Good afternoon) |
| Greetings_2of2.zip | same | 84 | 4 (Good evening, Good night, Thank you, Pleased) |
| Days_and_Time_1of3.zip | `Days_and_Time/<N. Sign>/<clip>.MOV|.MP4` | 112 | 8 (Sunday ... Saturday, Today) |
| Days_and_Time_2of3.zip | same | 99 | 7 (Tomorrow, Yesterday, Week, Month, Year, Hour, Minute) |
| Days_and_Time_3of3.zip | same | 87 | 6 (Second, Morning, Afternoon, Evening, Night, Time) |
| Pronouns_1of2.zip | `Pronouns/<N. Sign>/<clip>.MOV` | 105 | 5 (I, you, he, she, it) |
| Pronouns_2of2.zip | same | 63 | 3 (we, you (plural), they) |
| archive.zip (Kaggle) | `Indian/<1-9 or A-Z>/<n>.jpg` | 42,745 | 35 (digits 1-9, letters A-Z; **no 0**) |

- Clips per INCLUDE sign: 21-22 (Greetings, Pronouns), 14-15 (Days_and_Time). All 656 clips readable,
  1920x1080 at 25 fps, longest 4.4 s (109 frames). Extensions are upper case (.MOV, .MP4).
- **No sign is split across two parts**, so merging is a plain union: 656 files, 0 duplicates, 0 renamed.
- Kaggle: 1,200 photos per class (C 1,447, I 1,379, O 1,429, V 1,290); sizes vary (sampled: 128x128 mostly,
  some 640x480, 1920x1088 and 1088x1920). No train/test split folders. All sampled files readable.
- Importer rule confirmed: the folder directly above a file is the sign's name; `"48. Hello"` -> `Hello`.
  Signs are grouped by (name, part of speech from the category folder), so nothing is counted twice.

Merged trees (outside the project, not committed):
`Downloads\include_merged\<Category>\<N. Sign>\clip` and `Downloads\kaggle_letters\<A-Z|1-9>\photo.jpg`
(the `Indian\` level stripped with `--strip 1`).

## 5. Dry run

`python scripts/import_videos.py <root> --dry-run` (12 per sign for INCLUDE, 16 for Kaggle):

| Category | Signs | Clips available | To import | Flags |
|---|---:|---:|---:|---|
| Greetings | 9 | 190 | 108 | 4 new signs (Hello, Alright, Good evening, Pleased); 5 reuse existing/pack entries |
| Pronouns | 8 | 168 | 96 | all reuse pack entries; "I" goes to the pronoun `w_i`, not the letter I |
| Days_and_Time | 21 | 298 | 252 | all reuse pack entries; "Second" (time unit) shares the ordinal "second" entry |
| Letters/digits (Kaggle) | 35 | 42,745 | 560 | letters join the alphabet pack, digits the built-in 1-9 |

No empty folders, no unreadable files, no sign with fewer than 3 clips (minimum 14), no label collisions
after the fixes below.

## 6. Import

| Category | Signs imported | Samples added | Clips skipped (no hand) | Time |
|---|---:|---:|---:|---:|
| Greetings | 9 | 108 | 0 | |
| Pronouns | 8 | 96 | 0 | |
| Days_and_Time | 21 | 252 | 2 (Hour MVI_5050, Tomorrow MVI_5034) | 2,265 s for INCLUDE (6 workers) |
| Letters/digits | 35 | 560 | 8 (C x3, Q x2, S x3) | 65 s |
| **Total** | **73** | **1,016** | **10 of 1,026 tried (1.0%)** | |

Skipped clips were replaced by spare clips of the same sign, so every sign got its full 12 (videos) or 16
(photos) samples. Importing the INCLUDE folder a second time added 0 samples ("456 already imported").

Investigation before the import (not after): on a full-body INCLUDE clip ("Second", MVI_5056) the hand was
found in only 5 of 48 frames. Measured causes: the mirror/handedness logic was not involved (it only assigns
hands that were found); raising the processing width from 640 to 960/1280/1920 px gave 7/45/6 of 48 (no
consistent gain - MediaPipe's palm detector rescales the whole frame anyway); lowering the hand-detection
confidence from 0.5 to 0.3 gave 47/48, and 16 -> 29 of 40 on a second clip, with no change on clips that
were already fine. The importer now uses 0.3 for dataset video (the live browser keeps 0.5).

## 8. Training

Trained through the API (`POST /api/train`, augmentation x10, the app's default), 278 s wall time:

| | Value |
|---|---|
| Signs / real clips / training vectors | 73 / 1,016 / 11,176 |
| Chosen classifier (by 3-fold CV) | SVM (logistic regression 0.833) |
| cv_accuracy (3-fold, split by clip) | **0.848** |
| macro_f1 / weighted_f1 | **0.832** / 0.849 |
| signer_cv | not available - no signer labels in either dataset |

**This cross-validation splits by clip, so repetitions by the same signer in the same session sit on both
sides; it overstates accuracy.** The held-out evaluation by recording session is in EVAL_REPORT.md.

Weakest 20 signs (F1 from the 3-fold CV): Today 0.38, He 0.40, Yesterday 0.40, Sunday 0.42, She 0.47,
Evening 0.53, You 0.58, Tuesday 0.59, Good evening 0.63, Night 0.64, Good morning 0.67, Good night 0.67,
Friday 0.67, Second 0.67, Thursday 0.67, Tomorrow 0.67, Saturday 0.69, Time 0.70, I 0.72, Minute 0.72.
All letters and digits scored higher than these.

Top confusions: He -> She (8), Yesterday -> Thursday (4), You -> I (4), Good evening -> Good morning (3),
She -> He (3), Today -> Tomorrow (3), Good morning -> Good night (2), F -> G (2).

## 9. Sanity check through /api/predict

Real clips run through the running server (top-1, and the confidence state with the default, not yet
calibrated cut-offs):

- Clips **used** in training: 9/9 right.
- Clips **not used** in training (other repetitions of the same signers; other photos of the same set): 15/16
  right. The one miss was `Hour/MVI_5050`, which has no detectable hand (the API answers "no hands detected",
  the same clip the importer skipped). Confidence was clearly lower on unused clips (several 0.46-0.64).

These are training-set signers, not a real test. **Real webcam accuracy is unverified.**
