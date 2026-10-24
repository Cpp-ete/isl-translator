# Notices and credits

## Datasets - NOT included in this repository

No videos, photos or landmark recordings from any dataset are in this repository. To reproduce the shipped
model, download the datasets yourself, accept their terms, and import them (README.md, "Importing the INCLUDE
and Kaggle datasets").

**INCLUDE - Indian Lexicon Sign Language Dataset**
A. Sridhar, R. G. Ganesan, P. Kumar, M. Khapra. *INCLUDE: A Large Scale Dataset for Indian Sign Language
Recognition.* ACM Multimedia 2020. https://zenodo.org/records/4010759 - licensed **CC BY 4.0**.
This project used the Greetings, Pronouns and Days_and_Time categories. Models and evaluation results derived
from it must credit the authors as above.

**Indian Sign Language letters and digits (Kaggle)**
A photo set downloaded from Kaggle as `archive.zip` (folders `Indian/1-9`, `Indian/A-Z`). The exact dataset
page and its licence were **not recorded** with the download. **Check the original dataset page and its
licence before any use beyond private experiments**, in particular before commercial use or redistributing a
model trained on it. `python scripts/licence_audit.py --strict` fails until the licence is filled in
`backend/datasets.json`.

## Third-party software

| Component | Use | Licence |
|---|---|---|
| Google MediaPipe Tasks Vision 1.1.0 (`frontend/vendor/mediapipe/`, wasm downloaded by `scripts/download_models.py`) | hand, pose and face landmarks in the browser | Apache-2.0 |
| MediaPipe models: hand_landmarker, pose_landmarker_lite, face_landmarker (downloaded, not in the repo) | landmark models | Apache-2.0 (Google) |
| MediaPipe Python package (optional, dataset import) | landmarks from dataset videos/photos | Apache-2.0 |
| OpenCV (optional, dataset import) | video decoding | Apache-2.0 |
| FastAPI, Starlette, Pydantic | web API | MIT / BSD-3-Clause |
| Uvicorn | web server | BSD-3-Clause |
| NumPy, scikit-learn, joblib | features and classifier | BSD-3-Clause |
| PyTorch (optional, `scripts/evaluate.py --compare`, `research/`) | sequence-model experiments | BSD-3-Clause |
| Playwright, axe-core (via axe-playwright-python) (tests only) | browser tests, accessibility audit | Apache-2.0 / MPL-2.0 |

The ISL portal dictionary word list in `backend/dictionary_words.txt` contains only the words (labels), no
signs or videos.
