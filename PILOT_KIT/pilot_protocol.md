# Pilot protocol (template)

## Purpose
Find out whether the ISL Translator helps a Deaf signer and a hearing staff member complete **short, routine
exchanges** (greetings, days and times, short confirmations) at one front desk, and where it fails. It is not a
test of interpreting: anything important, medical, legal or financial goes through a qualified ISL interpreter
or writing, every time.

## Site and people
- **Site:** one desk with steady lighting and a plain wall behind the signer (for example a college office).
  Fill in: ______________________
- **Participants:** 6-10 Deaf adult ISL users who consent; 2-3 staff members. Nobody under 18 without guardian
  consent and ethics approval.
- **Team:** a facilitator, a qualified ISL interpreter or Deaf ISL advisor present throughout, a note-taker.

## Set-up (before day 1)
1. Host the app over HTTPS (DEPLOY.md), set an access code, check the camera on the actual device.
2. Agree the vocabulary with the ISL advisor. The app only knows the signs in its **Vocabulary** tab; regional
   variants of a sign may not be recognised. Record extra takes with consenting signers (Record signers tab)
   for signs that are weak in EVAL_REPORT.md, then retrain.
3. Run `python scripts/evaluate.py --apply` after any retraining so the confidence cut-offs match the model.
4. Print the reviewed consent form, the survey and the sheets.

## Session (about 30 minutes per participant)
| Step | Minutes | What happens |
|---|---|---|
| Welcome, consent | 5 | Explained in ISL (advisor/interpreter). Paper consent form, plus the app's consent screen if recordings are kept. |
| Introduction | 3 | The app's 3-step introduction; camera-setup check until all ticks are green. |
| Practice | 5 | 3 signs of the participant's choice from the Vocabulary list. |
| Tasks | 12 | The 6 tasks below, in random order. |
| Survey | 5 | 5 questions, answered in ISL through the interpreter or in writing. |

### Tasks (adapt to your vocabulary; each is one short exchange)
1. Greet the staff member and ask how they are ("Hello", "How are you").
2. Say which day you will come back ("Monday" ... "Saturday", "Tomorrow").
3. Say a time of day ("Morning", "Afternoon", "Evening").
4. Say how long ("1 hour", "5 minutes").
5. Thank the staff member ("Thank you").
6. The staff member answers with a scenario phrase button (Text -> Sign tab); the participant says whether the
   animation was understandable.

## What to record (metrics_sheet.csv)
- Per sign attempt: the intended sign, the app's result and its state (confident / uncertain / not understood).
- Repeat rate: how often "Please repeat" was used or the participant had to sign again.
- Task completion: completed with the app alone / with help / not completed.
- Time per task.
- Every incident (incident_log.csv), especially a **confident but wrong** result.

## Stop rules
Stop the session at once if the participant wishes, if a wrong confident result could lead to harm, or if the
participant is distressed. Pause the whole pilot and review if more than 1 in 10 confident results are wrong.

## Data handling
- The app never stores video. With consent it stores landmark recordings under a random signer ID.
- Keep paper consent forms locked away; never type names into the app.
- Withdrawal: Record signers tab -> Withdraw a signer (or `DELETE /api/signers/<id>`); this deletes the
  recordings, sessions and log entries and retrains without them.
- Report anonymous counts only.

## Analysis
Recognition accuracy = right / attempts, separately for confident and uncertain results; repeat rate; task
completion rate; survey answers; incidents. Compare with EVAL_REPORT.md: expect real-world numbers to be
**lower** than the lab numbers there.
