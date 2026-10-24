# Continuous ISL recognition - EXPERIMENTAL, UNVERIFIED

**This folder is research groundwork. It is not used by the app, not wired into the UI, and nothing in it has
been shown to recognise real continuous Indian Sign Language.** It has only been run on tiny synthetic data
(`tests/test_research_ctc.py`), to check that the shapes, the CTC loss and the decoding work.

The app itself recognises *isolated* signs: one sign per raised-hands segment. Real signing is continuous,
with co-articulation between signs, facial grammar and spatial references. Recognising that needs a sequence
model trained on sentence-level data, which this project does not have.

## What is here

| File | What it is |
|---|---|
| `ctc_model.py` | Conv1D + BiGRU encoder with a CTC head (gloss sequence out, no frame alignment needed), greedy decoding, word error rate. Uses the same per-frame landmark features as the app. |
| `datasets.py` | Loaders for a simple manifest + landmarks layout (see below), a converter from MediaPipe Holistic arrays to this app's frame format, a word vocabulary, and `pseudo_sentences()` which glues isolated clips into fake sentences for smoke tests or pre-training. |

## Datasets (links and licences only - nothing is downloaded by this code)

| Dataset | What | Where | Licence |
|---|---|---|---|
| **iSign** (Joshi et al., ACL Findings 2024) | ~118k ISL video / English sentence pairs, with pose data | https://exploration-lab.github.io/iSign/ (data via the Hugging Face hub, `Exploration-Lab/iSign`) | **Not verified here.** Read the dataset card and terms before downloading; assume research / non-commercial use only until you have checked. |
| **CISLR** (Joshi et al., EMNLP 2022) | Word-level ISL corpus (~4.7k words, ~7k videos) | https://github.com/Exploration-Lab/CISLR | **Not verified here.** Check the repository's licence and the terms of the source videos. |
| **INCLUDE** (Sridhar et al., ACM MM 2020) | Word-level, 263 signs, already used by the app | https://zenodo.org/records/4010759 | CC BY 4.0 (attribution required) |

The URLs above were written from memory and could not be checked from this machine (no browsing during the
build). Confirm them, and the licences, before relying on them.

## Preparing data for the loaders

The exact file layout of the iSign and CISLR releases was not available while writing this, so the loaders
read a neutral intermediate layout you create once:

```
my_dataset/
  manifest.csv          id,text
  poses/<id>.npy        [T, 75, 3]  (33 pose + 21 left hand + 21 right hand, MediaPipe Holistic order)
                        or [T, 543, 3] (with the 468 face points)
  poses/<id>.json       or frames in this app's own format
```

If a release ships `.pose` files (pose-format library) or videos, convert them to one of these forms. For
videos, `scripts/import_videos.py`'s `MediaPipeExtractor` produces this app's frame format directly.

## A first experiment (not run here on real data)

```python
from research.continuous.datasets import ManifestDataset, Vocabulary
from research.continuous.ctc_model import CTCRecognizer, ctc_loss, frames_to_features, pad_batch
ds = ManifestDataset("my_dataset")
vocab = Vocabulary(text for _, text, _ in ds)
model = CTCRecognizer(n_feat=136, n_glosses=len(vocab.itos) - 1)
# batches of frames_to_features(frames) + vocab.encode(text) -> ctc_loss -> optimiser step
```

Report word error rate on signers that are not in the training set, never on clips of seen signers.

## Known gaps

- English sentences are not glosses: training on English words as targets ignores ISL word order.
- No facial grammar (eyebrows, mouthing, head movement) beyond what the landmarks carry.
- No model of spatial reference, classifiers or role shift.
- Pseudo-sentences built from isolated clips have no co-articulation; a model trained only on them will not
  transfer to real signing.
