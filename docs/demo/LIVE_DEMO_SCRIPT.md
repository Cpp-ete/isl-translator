# Live demonstration - recording script (about 4 minutes)

The video `ISL_Translator_demo.mp4` replays recorded landmark data (no camera was available when it was made).
For the submission, record this live demo yourself with Windows Game Bar (Win + Alt + R starts/stops recording;
videos go to `Videos\Captures`) or OBS Studio.

## Before recording
1. Close other programs (training and the camera need memory). Run `start.bat`, wait for http://localhost:8000.
2. Light from the front, plain background, camera at chest height, head, shoulders and both hands in view.
3. Translate tab -> **Start camera** -> **Check camera setup** until all checks are green.
4. Settings -> tick **Recognition debug view** (shows L/R hand labels and the top-3 guesses).
5. Look at the **Demo words** panel: practise those signs with the **Show** buttons (Text -> Sign replays them).

## Scenes
| # | Show | Say (or caption) |
|---|---|---|
| 1 | Home screen, disclaimer footer | "ISL Translator: a limited-vocabulary sign-to-English aid. Not an interpreter." |
| 2 | Words & sentences mode: sign two demo words, e.g. SHE then SAD; lower the hands between signs | "Each sign appears as a chip; after a pause the grammar builds the sentence." |
| 3 | A sign it is unsure about (grey chip with ?) | "Uncertain signs are shown with a question mark and are not spoken." |
| 4 | Debug view: L/R labels on the hands, the top-3 guesses | "This shows what the model sees." |
| 5 | Fingerspell mode: hold R, A, V, I still, one by one | "Letters are read from a handshape held still." |
| 6 | Text -> Sign: type "Hello, how are you?" | "Replies are shown as signs." |
| 7 | Vocabulary tab, Teach & Train tab | "Exactly these signs are known; new ones can be taught." |
| 8 | Run `.venv\Scripts\python tests\webcam_check.py` and show the results table | "Measured on my camera: X of 30 recognised." |

## Honest notes for the voice-over
- Say the measured figure: 62.1% of word signs right first time on recording sessions the model never saw.
- If a sign is not recognised, say so and repeat it - that is the real behaviour.
