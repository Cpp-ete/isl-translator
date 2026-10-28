# Changelog

## Unreleased - stricter "confident" cut-off
- Calibration now leaves a precision margin: "confident" is set where it is right at least 97% of the time (was 95%,
  which the report half fell below: 93.7%). `scripts/evaluate.py` `PRECISION_CALIB`; test_regression_gate.py checks it.
- Result (held-out, as the app is used): confident in-vocabulary answers right 93.7% -> 97.4%, confident share
  64.1% -> 57.3%, uncertain 31.9% -> 38.6%; false rejects unchanged at 4.0%. Never-trained signs shown confident
  39/78 -> 30/78 (50.0% -> 38.5%). Confident threshold 0.46 -> 0.60.
- Tooling: `evaluate.py` saves the held-out predictions (`<out-json>_rows.json`); `--recalibrate` changes the
  thresholds from them without retraining.

## 2.2.1 - 2026-10-28: more clips for the weakest signs
- Data: 100 more INCLUDE clips (`scripts/fetch_include_subset.py`, only clips not imported before) for Good, Fast,
  Old, Healthy, How are you, Good morning, Good evening, It (now 21 each), Minute and Morning (14 each); 1,312
  recordings, 106 signs. Model retrained (in-app grouped cross-validation 93.8% -> 94.3%), thresholds recalibrated.
- Held-out sessions, as the app is used (F1): Healthy 0.38 -> 0.81, How are you 0.50 -> 0.85, Fast 0.29 -> 0.54,
  Old 0.38 -> 0.53, Thursday 0.42 -> 0.63; worse: Good morning 0.67 -> 0.50, Good evening 0.58 -> 0.41, It
  0.67 -> 0.53, Night 0.55 -> 0.35. Word signs: macro-F1 0.644 -> 0.651, top-3 82.0% -> 82.6%, top-1 63.3% -> 62.1%
  (test set now has 100 more clips of the hardest signs). False rejects 5.5% -> 4.0% (target < 5% now met);
  confident answers right 98.0% -> 93.7%; never-trained signs shown confident 34/78 -> 39/78.
- Not improved: Sunday, Second, Tomorrow, Tuesday (INCLUDE has only 2-3 more clips of each; record them in the
  app). Good vs Good morning / Good evening stays ambiguous: the phrases begin with the sign GOOD.
- Fix (grammar): GOOD followed by MORNING / AFTERNOON / EVENING / NIGHT - how the greeting is often signed, and
  how the segmenter can cut it - gave "Morning, good."; it is now "Good morning." (test_grammar.py).

## 2.2.0 - 2026-10-27: live-recognition audit
- Fix (main cause of poor live recognition): word signs were trained on whole recordings, but the live app sends
  only what the browser segmenter cuts (a median 52% of the clip). Training now uses the whole clip and the live
  cut (`ISL_TRAIN_VIEW=both`), with `backend/segment.py`, a Python port of `segmenter.js` that cuts all 652 word
  clips identically (tests/test_segment_parity.py). Held-out sessions, as the app is used: 51.8% -> 63.3% top-1.
- Fix: letter/digit photos mostly had no body pose (hand-centred features) while the live camera always has one;
  letters/digits are now learned and recognised without the body pose (`ISL_SPELL_WITHOUT_POSE=1`).
- Feature set v2 (default): adds wrist velocity and the right-left wrist vector (FEATURES.md); the model file
  records its feature set and training view, so older models keep working.
- `scripts/evaluate.py --live`: evaluates as the app is used (live cuts, mode-aware, missed signs count).
- Audit tools: `scripts/parity_eval.py`, `scripts/letters_parity.py`, `scripts/parity/browser_vs_python.py`
  (browser vs importer landmarks: mean distance 0.0024-0.0033 image heights), `scripts/parity/compare_all.sh`.
- Recognition debug view (Settings): L/R labels on the tracked hands; frames, hands, novelty and margin under the
  top-3 guesses. `tests/webcam_check.py`: sign the demo words with a real camera and get a results table.
- Confidence thresholds recalibrated; trade-off documented: unknown signs shown as confident 6/78 -> 34/78.
- Fix: the trainer's cross-validation is grouped by recording (a clip's whole and cut versions could fall in
  different folds and inflated the in-app figure to 96.6%; grouped: 93.8%).
- Fix: after in-app training, correctly recognised signs (99%) could be rejected as not understood: a clip's own
  whole/cut twin was counted as its nearest neighbour, so the novelty scale collapsed. Twins are now excluded
  (found by e2e_grammar / e2e_pilot; the shipped model was trained before the fix and calibrated on its own scale).
- Tests: segmenter parity, training view, spell-mode pose, feature invariances (body-relative, not hand-centred),
  grouped folds, novelty scale with twin clips.

## 2.1.0 - 2026-10-26: word and sentence translation
- Fix: the Translate tab answered mostly with letters and digits. New **Words & sentences / Fingerspell** switch:
  words mode never answers with a letter or digit (`/api/predict` `mode`), fingerspell mode only with them.
- Vocabulary: 33 INCLUDE adjectives imported (196 clips, 6 per sign), 106 signs in total;
  `scripts/fetch_include_subset.py` fetches chosen INCLUDE signs over HTTP range requests (no 57 GB download).
- Model: temporal 1D-CNN (`backend/seqnet.py`, PyTorch CPU, now in requirements.txt) chosen by the trainer's
  model selection; held-out-by-session top-1 54.7% (2.0: 43.4%); confidence thresholds recalibrated.
- Grammar: possessives (I MOTHER DOCTOR -> "My mother is a doctor."), articles, adjective + noun phrases,
  "and" lists, implied "go to <place>", greetings ("Hello, how are you?"), part of speech for words without one.
- Demo words panel: the signs with the best held-out F1 and sentences made only from them, each replayable.
- Fix: a sign exactly at the confidence cut-off was "uncertain" (0.6 - 0.5 < 0.1 in floating point), Python and JS.
- Fix: `train(model_name="cnn")` raised KeyError for small vocabularies.
- A model that needs a missing package (PyTorch) now says so instead of silently showing "not trained".
- Security: https-only downloads in scripts, MD5 marked as integrity check (Bandit: 0 High, 0 Medium);
  vulnerable transitive packages upgraded (pip-audit clean).
- Tests (SE Lab 10): designed test cases (EP, BVA, decision table, state transition, property-based with
  Hypothesis, security, performance), CNN tests, coverage/JUnit/HTML reports and lint/security/audit in CI.

## 2.0.2 - 2026-10-25
- Fix (Record signers): a late refresh of the signer/session lists reset the operator's choice, so "Resume"
  could silently do nothing. The lists now keep the current selection. Found by a CI run on GitHub's slower
  Linux runner; regression check added to tests/e2e_pilot.py.
- Tests: e2e_pilot uses a fixed fake speech engine (CI's Chromium has no voices) and checks the no-voices
  fallback.

## 2.0.1 - 2026-10-25
- Fix: a request with a sign id hundreds of characters long (e.g. `GET /api/samples/xxx...`) returned HTTP 500 on
  Linux ("File name too long"); ids are now length-checked before any file access, also in dataset `.zip`
  import. Found by the first GitHub Actions run (Linux); the Windows test runs had not shown it. Regression test
  added. The `v2.0.0` tag points to the commit before this fix.

## 2.0.0 - pilot-ready release (2026-10-24)

### Data
- Imported the INCLUDE Greetings, Pronouns and Days_and_Time categories (456 clips, 38 signs) and the Kaggle
  ISL letters/digits photos (560 photos, 35 signs). See DATASET_REPORT.md.
- `scripts/merge_parts.py`: merge datasets split into several zips/folders (no originals changed).
- Importer: no duplicate samples when a folder is imported twice (tops a sign up instead); clips without a
  visible hand are replaced by spare clips; parallel extraction (`--workers`); hand-detection confidence 0.3 for
  dataset video (measured: 5/48 -> 47/48 frames with hands on a full-body clip); split folders
  (`train/`, `test/`, `data/` ...) never become signs; signs reuse their starter-pack entry, so adding a pack
  later does not duplicate "Sunday" or "Thank you"; the letter "I" and the pronoun "I" stay separate;
  `--dataset` source tag; a `.zip` path gets a clear "unzip it first" error.
- Every sample has provenance (`samples/_meta.json`: source, signer, file); licences per source in
  `backend/datasets.json`; `scripts/licence_audit.py` fails on untagged samples; `scripts/data_card.py`.

### Safety and honesty
- Every recognised sign is *confident*, *uncertain* (greyed, "?", not spoken by default) or *not understood*;
  cut-offs calibrated on held-out data by `scripts/evaluate.py --apply` (target false-reject rate < 5%).
- "Please repeat" button (text + speech); persistent disclaimer footer; Vocabulary tab listing exactly the
  signs the model knows; opt-in local log of failed recognitions (landmarks only, never video).

### Usability and accessibility
- Mobile-first layout (checked at 360x640, 768x1024, 1400x900), large-text and high-contrast modes, skip link,
  keyboard-operable ARIA tabs, visible focus, axe-core audit with no serious/critical issues.
- Speech: on/off, language, voice, speed, "speak last sentence"; graceful when no voices exist.
- 3-screen first-run introduction with a live camera-setup check (lighting, distance, body, hands).
- Scenario phrase buttons (hospital desk, bank, college office) that only use signs with recordings.
- Installable PWA: manifest, icons, service worker (app shell offline; MediaPipe files cached after first use).

### Consent and data collection
- Consent screen with versioned text, pseudonymous signer IDs, optional age band / dominant hand / region,
  guardian consent for under-18s.
- "Record signers" mode: reference replay, operator accepts/rejects each take, resumable sessions.
- Withdrawal deletes a signer's samples, sessions and log entries and retrains without them.

### Backend and deployment
- Optional access code / per-user tokens (constant-time check, lock-out after repeated failures).
- Configuration via environment variables only; JSON request logs without personal data.
- Request-size limits and strict validation of landmark frames (fuzz-tested: no 500s).
- Daily backups with rotation (newest 7), `scripts/backup.py` / `scripts/restore.py`.
- Production Dockerfile (non-root, health check, volumes) and compose file - **not built here (no Docker)**.
- DEPLOY.md (free tier with HTTPS, college server behind Caddy/nginx), GitHub Actions workflow.

### Evaluation
- `scripts/evaluate.py`: held-out evaluation by signer, else by recording session, never by clip within a
  group; top-1/top-3, macro-F1, per-sign F1, confusions, calibration; OOV and random-motion rejection; optional
  1D-CNN comparison (separate, memory-limited run). EVAL_REPORT.md, reports/eval.json.
- Measured (2026-10-25): 43.4% top-1 / 62.7% top-3 with whole INCLUDE recording sessions held out; 95.3% on
  held-out letter/digit photos; calibrated thresholds reject 2.4% of real signs, but only 5.2% of never-trained
  signs (18.8% of those are shown as a confident wrong word).
- Sequence-model comparison (5 folds, augmentation x3 for both): 1D-CNN 52.2% vs SVM 35.3% top-1 on held-out
  sessions. Not adopted yet: no signer split exists to meet the adoption rule; documented as the next step.
- Regression gate on a fixed fixture of real landmark data (fails on a drop of more than 3 points).

### Research (experimental, not used by the app)
- `research/continuous`: CTC model skeleton and loaders for a manifest + landmarks layout (for CISLR/iSign
  after conversion); smoke-tested on synthetic data only.

### Fixed during final verification
- Server hang: with per-request JSON logs on by default, any launcher that piped the server's output without
  reading it (the e2e tests did) froze the server after ~32 requests. Default log level is now WARNING (INFO in
  Docker, where output is always read); regression test `tests/test_server_output.py`.
- Accessibility (found by axe-core): the recognised-sign list had an aria-label without a role; the sign-list
  checkboxes were labelled only by a tooltip. Both fixed; no serious/critical axe issues at 3 screen sizes.
- Phones: long speech-voice names widened the page by 46 px at 360 px; the pinned header took ~150 px of a
  640 px screen. Both fixed.
- Restore into a Docker volume would have failed (the mount point cannot be moved); restore now empties the
  folder in place after saving a safety backup.
- `ISL_IMPORT_WORKERS` caps the folder-import worker processes on machines short of memory.

### Measured but left unchanged
- Segmenter defaults: 94.1% of the 456 real INCLUDE clips are cut into exactly one sign; the best grid setting
  (95.2%) needs a much lower hand-raise line, which would misfire on desk-height webcams, so it was not adopted.
