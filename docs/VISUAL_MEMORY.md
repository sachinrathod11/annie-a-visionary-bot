# Annie visual memory: M1 Mac quick start

> This is the original memory-only guide. The primary target is now an RTX 3050 gaming PC: use [the updated perception/robotics guide](RTX3050_ROBOT.md). The interface defaults to `qwen2.5:3b`; select `bot_annie` to use the original model. Observations and generated answers now run in background jobs, and Live robot is an additional tab.

This extension keeps the original Ollama/Mistral brain, voice controller and ESP8266 firmware. It adds a separate laptop interface that stores camera observations, retrieves image evidence using CLIP, asks the existing LLM about retrieved records, and learns relevance scores from feedback. It never sends motor commands.

## Install on your Mac

Use Python 3.11 or 3.12 in a terminal inside this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-vision.txt
```

Install and open Ollama for macOS, then create the model from the **existing** Annie Modelfile:

```bash
ollama pull mistral
ollama create bot_annie -f models/bot_annie.modelfile
ollama list
python -m streamlit run vision_app.py
```

Open the localhost URL printed by Streamlit. On first image/search use, OpenCLIP downloads pretrained weights into `data/model-cache/`. Allow time and disk space for this; setup needs internet. After models are cached, processing is local. The default CLIP implementation uses CPU on M1 for compatibility. Ollama manages its own Apple Silicon acceleration. Avoid running the optional voice pipeline concurrently if memory is tight.

The exact model name is now shared by `mind.py`, `perf_test.py` and the memory app. To use an existing model with another name:

```bash
export ANNIE_LLM_MODEL=annie_bot
```

This must be the name of the custom Annie model you actually created, not an assumption about which models exist. `OLLAMA_HOST` defaults to `http://localhost:11434`. `ANNIE_MEMORY_DIR` defaults to `data/visual-memory`.

## First demonstration

1. In **Observe**, enter a location such as `Study area`.
2. Upload several real photos or choose **Laptop camera** and grant camera permission. Save observations of a red bottle, a blue bottle, a bag and a desk. Optional notes are user annotations, not machine-generated descriptions.
3. Move/remove the bottle. In **Recall**, ask `Have you seen a red bottle?`.
4. Inspect the returned photos, observation IDs, UTC timestamps and location labels. The LLM reads metadata and notes; this text-only Mistral model does not inspect pixels. CLIP performs the image/text matching.
5. Mark matches **Wrong**, **Partial**, or **Correct**. Ask several differently worded questions and rate results.
6. In **Feedback & learning**, train after at least 12 unique question–observation ratings, across 3 questions and 2 different rating values. Five or more distinct questions enables a small held-out evaluation.
7. Repeat searches with learned ranking enabled and disabled. Show both successful and failed retrievals. Feedback is persistent after restarting.

The threshold starts at 0.20 as an uncalibrated starting point. CLIP scores are **not probabilities**; tune on your own positives and absent-object questions. A high score is not confirmation of color, unique object identity or current location. If Ollama is stopped, image retrieval still works and its error is shown explicitly.

## Periodic observations

For continuous capture from a webcam attached to the **Mac running Python**:

```bash
source .venv/bin/activate
python -m visual_memory.capture --location "Study area" --interval 5
```

Leave this terminal running; open the UI in a second terminal. Ctrl+C stops recording. Both processes use the same database by default. Recent static frames at the same location are skipped within a 60-second window; later visits are saved again. This simple duplicate heuristic can miss subtle scene changes. Location changes require restarting capture with the new label. `--camera 1` selects another locally attached camera.

The uploaded ZIP does not include a camera, video-stream firmware, wheel encoders or automatic localization. A camera mounted on the robot must supply images to the Mac through an appropriate connection; the included ESP8266 motor firmware does not stream video. A laptop webcam is enough to test the memory pipeline. A cloud-hosted process cannot open your Mac webcam through OpenCV; run capture locally, or use the browser's one-shot camera input.

## What regression learns

The features are cosine similarity, word overlap with user notes, and word overlap with the location label. Ridge regression predicts `rating / 2`. Final ranking blends 70% cosine similarity with 30% clipped predicted relevance. The minimum-similarity gate remains in force. Re-rating a question–observation pair replaces its label, avoiding duplicate voting.

Training is explicitly triggered after feedback collection. It updates the retrieval model, not CLIP, Mistral, motor control or navigation. Model weights and feedback stay in SQLite and are scoped to the embedding-model identifier.

For at least five distinct questions, training holds out 20% of question groups (minimum one), reports rating mean absolute error against the cosine baseline, then fits the saved model on all feedback. Related paraphrases may still be correlated: this small convenience split is not a research benchmark. Lower rating error does not prove improved retrieval. Do not claim improvement unless your separate evaluation supports it.

## Evaluate and present honestly

Create a small real photo collection with known objects, colors, rooms and timestamps. Write a separate set of questions with relevant observation IDs; include requests for objects absent from the collection. Keep evaluation questions out of feedback used to fit the final model. Compare baseline and learned retrieval using Recall@3, false positive rate on absent-object queries, and query latency. Record hardware, model versions, threshold and dataset size. Do not use synthetic unit-test vectors as accuracy results.

The current version indexes **whole frames**, so small objects, similar colors, repeated objects and clutter can confuse retrieval. It does not include object detection/crop embeddings, autonomous navigation, SLAM or object permanence tracking. Those are future extensions. Memories are historical observations, not proof that an object is currently at a location.

Suggested accurate project description after local validation:

> Extended the Annie differential-drive robot platform with CLIP-based visual memory, SQLite observation storage, retrieval-augmented answers through its existing Ollama/Mistral model, and a feedback-trained ridge-regression ranker.

Credit the upstream Annie project for its existing robot, ESP8266 control, speech pipeline and model prompts. Describe the vision and memory extension as your contribution. Keep captured images, downloaded weights and private feedback out of Git; the default `data/` directory is ignored.

## Original robot and voice pipeline

The original entry point remains `python mind.py`. Install `requirements.txt` plus its external audio dependencies and a compatible Piper executable/voice model if you want speech. That setup is optional for the visual-memory interface. Whisper now defaults to CPU/int8, which is supported on M1; it does not use Apple's MPS backend. NVIDIA users can set `ANNIE_WHISPER_DEVICE=cuda` and `ANNIE_WHISPER_COMPUTE=float16`.

The first memory-only version retained the original firmware. The current [reliability update](RELIABILITY_AUDIT.md) fixes legacy bench timing/PWM/direction/authentication and replaces the old voice sender. Guarded sensor firmware remains the physical-control path. Visual retrieval never executes an LLM-generated action. Location labels remain manual even when the robot moves.

## Verification

Core tests need only NumPy and Pillow:

```bash
python -m unittest discover -s tests -v
```

These tests cover persistence, timestamps, duplicate suppression, model separation, similarity filtering, feedback upserts, regression training, question-group evaluation and Ollama request construction. They do not establish real CLIP accuracy, real Ollama responses, Mac camera access or physical robot behavior.

Development verification also passed the Streamlit search/feedback interface test with mocked model calls (9 tests total), and a real OpenCLIP CPU smoke check on Linux: image and text encoders produced finite 512-dimensional vectors and the saved image was returned by the retrieval pipeline. The smoke image was a synthetic solid-color image, not an object-recognition benchmark. Actual Ollama answers, camera permissions and performance on the M1 Mac still require local validation.
