# What this app cannot do

The ISL Translator is an **assistive aid that recognises a fixed list of isolated signs** (see the
Vocabulary tab). It is not an interpreter. This page lists what it does not handle, so nobody relies on it
for those things.

## Language

- **Limited vocabulary.** It is a limited-vocabulary word and sentence translator, not a full ISL translator. It
  recognises only the signs it was trained on (106 in the current model: 71 words/phrases, 35 letters/digits for
  fingerspelling). Any other sign is either rejected ("not understood"), shown as uncertain, or - the dangerous
  case - mistaken for a known sign. Measured on 7 signs left out of training (EVAL_REPORT.md): 14.1% rejected,
  47.4% shown as uncertain and **38.5% shown as a confident wrong word** - higher than release 2.1 (7.7%, same test), the
  price of the better live recognition in 2.2 (reports/audit/AUDIT.md). Keep a human in the loop.
- **Accuracy on new signers.** 62.1% top-1 for word signs when whole recording sessions are held out and the
  input is exactly what the live app sends (the best available proxy
  for a new signer; neither dataset says who signed). Some signs are much weaker than others (EVAL_REPORT.md).
- **Signs made low.** The app only cuts a sign while a hand is above the raise line (shoulders + 0.6 shoulder
  widths); 5.8% of the dataset's word clips (44 of 752) never cross it (often Sunday, It, Today) and are not
  recognised live. A higher default was measured and rejected (2026-10-28, all 752 clips, current model): it cuts
  more clips but differently from how the model was trained, so fewer are recognised - right and confident 94.1% at
  0.6, 92.3% at 0.8, 91.4% at 1.0, 87.6% at 1.2, 70.2% at 1.5. Raise the setting only for a signer who signs low.
- **Sentences.** English is built by rules from the recognised signs (possessives, articles, tense from time
  signs, "go to <place>", questions from raised brows). Only short, simple sentences come out right; a misread sign
  makes a wrong sentence. There are no verb signs in the current vocabulary yet.
- **Continuous signing.** It expects one sign per "hands up ... hands down/still" segment. Fluent signing
  without pauses, co-articulation between signs and sentence-level grammar are not modelled. The
  `research/continuous` folder is an unverified skeleton only.
- **Facial grammar and non-manual markers.** Only a head shake (negation), a nod (affirmation) and raised
  eyebrows (question, optional face model) are read, with simple thresholds. Mouthing, eye gaze, cheek puffs,
  intensity and emotion are ignored.
- **Classifiers, role shift and use of space** (placing people or objects in signing space and pointing back to
  them) are not modelled.
- **Regional variants.** ISL varies by region and school. The training data (INCLUDE: recorded in one setting;
  the Kaggle letters: one set of photos) covers one variant per sign. A sign made the way another region makes
  it may be rejected or confused.
- **Fingerspelling speed.** Letters must be held still for about 0.4 s each. Normal-speed fingerspelling is too
  fast. The letter and digit models were trained on **still photos**, not video of real fingerspelling.
- **Digit 0** has no training data (the photo set has 1-9 only).
- **English output** comes from a small rule-based grammar (word order, tense from time signs, copula, simple
  questions/negation). Complex sentences come out wrong or stilted.

## People and scenes

- **Two people or more in view**: only one body is tracked; a second person's hands can be mixed in.
- **Signers the model has never seen**: the held-out evaluation by recording session (EVAL_REPORT.md) shows a
  large drop compared with clips of known sessions. Expect noticeably worse results for new people until
  their region's signers are recorded (Record signers tab, with consent).
- **Children, older signers, signers with limb differences, different skin tones, gloves, long sleeves**: not
  measured. The datasets do not document their signers.
- **Signs made low** (at waist height): the sign is only detected when a hand is raised into the signing space.
  On the 456 INCLUDE clips, 94.1% were cut into exactly one sign with the default settings; most misses were
  signs performed low (e.g. Sunday, It, Today). Raise "Hand-raise sensitivity" in Settings for such signers.

## Technical

- **Camera quality, lighting and framing** strongly affect tracking. Use the camera-setup check.
- **Real webcams and phones have not been tested** by the authors of this version; all accuracy numbers come
  from dataset clips and synthetic data. Expect them to be lower in real use.
- **Offline**: the app shell and models are cached by the browser, but recognition needs the app's server
  (which can run on the same laptop).
- **Speech output** depends on the voices installed on the device; some phones have no Indian-English or Hindi
  voice.

## Never use it for

Medical consent or diagnosis, legal matters, police statements, exams, emergencies, money transactions, or
anything where a wrong word could cause harm. Use a qualified ISL interpreter or writing.
