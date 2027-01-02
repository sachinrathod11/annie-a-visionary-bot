# Reliability fixes and retest procedure

The user's audit was run on an ASUS TUF A15, Ryzen 7 7435HS, 16 GB RAM, Windows 11 and RTX 3050 4 GB. They reported small-sample synthetic speech and chat tests, simulated movement/model-output tests, real image detection/search tests, and firmware source inspection. They explicitly did **not** run motor firmware on hardware. Treat those measurements as indications, not an accuracy benchmark.

## Changes made in response

| Report | Change | Remaining validation |
|---|---|---|
| Turn right omitted brackets/wrong sign | Fixed rules route simple moves before any LLM call; positive angular is left, negative is right | Repeat actual spoken-command tests; physical turning stays blocked on forward-only sensing |
| Stop chats; cannot listen while moving | Stop bypasses chat/planner and cancels motion and queued speech; input/transcription/motion/generation are separate workers | Voice stop still has pause/ASR latency; test microphone barge-in, use physical stop for emergencies |
| GPU image memory crash kills Live | Image tensors explicitly match model dtype; token IDs remain integer; recoverable GPU errors retry with fp32 CPU model; memory failure degrades recording rather than stopping independent camera/control | Actual crash traceback was not provided; run the opt-in CUDA test on the RTX laptop |
| Fresh voice installation fails | Pin speech/critical numerical dependencies; lazy model/audio imports; remove temporary WAVs; fresh-install CI on Windows/Linux | Windows microphone permissions, device selection and actual recognition remain local tests |
| Notes below similarity threshold ignored | Notes and detector-label matches form an independent retrieval lane; visual query removes conversational filler; uncertain candidates are optional and excluded from LLM answers | Repeat the original true/false photo set and report precision/recall; don't lower thresholds blindly |
| No conversation history | Retain six user/assistant turns in memory | Not persistent across process restarts; visual memory is persistent |
| TTS waits for complete response | Sentence buffer preserves punctuation and emits complete sentences during streaming | Piper executable/voice and playback must be tested locally |
| Ollama missing exits program | Generation errors are reported in a background worker; input and stop remain active | Test server loss during a real stream |
| `/bye` and negative integers broken | Preserve text; parse exit locally; strict signed numeric parser accepts labeled triples with/without brackets | Invalid model shape plans fail closed |
| Separate voice/vision programs | Live robot has typed/microphone instructions; CLI accepts `--camera`; `what do you see?` reads current, fresh detections from that session | Camera must be attached to the computer or connected by a working stream |
| Images accumulate | Delete observation/crops/ratings, keep event logs without image links; manual age cleanup and optional retention on new writes | Automatic retention is disabled by default |

No claim is made that detection recognizes every obstacle or that a robot will never collide. Memory is not a safety sensor: failure of camera, detector, range or control still blocks/stops movement. A process-wide CUDA fault can also affect the detector; the memory fallback cannot repair all CUDA-driver failures.

## Get the fix

Work only with `sachinrathod11/annie-a-visionary-bot`. Fetch branch `fix/voice-memory-reliability` and activate a Python 3.11/3.12 environment. Keep your existing CUDA-enabled PyTorch installation. Install:

```bash
python -m pip install -r requirements-robot.txt -r requirements-voice.txt
python -m pip check
python -m scripts.check_audio_stack
```

Windows sounddevice wheels include PortAudio; enable microphone access in Windows privacy settings and select a working default input device. On Linux, install `libportaudio2` with your OS package manager. The import diagnostic checks native/Python dependencies and mocked preprocessing; it does not record audio, download a Whisper model, or measure recognition accuracy. Typed commands and image functions do not require the optional speech stack.

Fresh Windows CI reproduced `ModuleNotFoundError: No module named 'pkg_resources'` inside CTranslate2's Windows loader with newer setuptools. The speech requirements pin setuptools 80.9.0 for that compatibility dependency. Linux headless CI starts PulseAudio explicitly; desktop Linux also needs a functioning audio service, not just the Python package.

## First repeat the failed commands without an LLM

```bash
python mind.py --text
```

Try `Turn right`, `Stop`, `reset stop`, `arm`, `Turn left`, and `/bye`. This mode is **simulation**, regardless of whether a robot is reachable. Simple movement rules do not load or contact a language model. Stop is latched; reset and arm are separate explicit instructions.

For chat/shape tests, start Ollama and select/create your model. The voice CLI retains `bot_annie` by default:

```bash
ollama create bot_annie -f models/bot_annie.modelfile
python mind.py
```

Text answers are the default; add `--speak` only with a compatible Piper binary/voice installed. Listening ends after an energy-based silence interval rather than always recording five seconds. This simple segmenter needs testing in real room/motor noise; it is not a validated neural VAD or echo canceller. Use headphones when testing simultaneous TTS/microphone input.

`--wake-phrase "hey annie"` enables a **transcription-based prefix gate**, not an always-on acoustic wake-word model. Standalone stop and exit still bypass the gate. Microphone capture continues while chat/motion runs, but transcription is serial and can add seconds of delay. It is not an emergency-stop replacement.

Connect vision in the same process:

```bash
python mind.py --text --camera 0
```

Or start a Live robot session in `vision_app.py` and use its Voice / typed instructions panel. Type `Annie, what do you see?` before enabling the local microphone. The microphone belongs to the computer running Python, not a remote browser. Model-generated shapes run in simulation only; no measured distances/angles are inferred from timed commands. Physical requests still require guarded firmware, valid sensors, fresh camera data and explicit arming; physical turning/backward are not enabled by this fix.

## Recheck the GPU path

Windows PowerShell:

```powershell
$env:ANNIE_RUN_GPU_TESTS="1"
python -m unittest discover -s tests -p test_reliability.py -v
```

This explicitly checks CUDA availability, image/text embedding dimensions, finite outputs, and that the encoder **did not silently fall back to CPU**. First use may download weights. Standard CPU CI checks the fp16-image/int64-token contract and mocked OOM recovery, and skips this actual-GPU check. `ANNIE_DEVICE=cpu` remains an explicit workaround. If CUDA still fails, save the full traceback, `python --version`, PyTorch/OpenCLIP versions, `nvidia-smi`, and the failing test name. Do not infer that passing the mock tests proves the RTX failure is resolved.

## Recheck photo search

Use the original two photos and query set, then add more distinct scenes/colors. Keep note-assisted results separate from image-only results. Search results disclose their source (`image`, `notes`, `detector_labels`). A text-only match does not prove what the image contains. All meaningful query words must be present in notes/labels/location to qualify through the text lane; a generic `bottle` label alone does not establish `red bottle`.

Enable **Include uncertain candidates below the visual threshold** only to inspect/rate missed images. They are labeled unverified and excluded from the generated answer. This avoids presenting the top image as a confident match when the object was never recorded. No improved recall/false-positive rate is claimed until your dataset is rerun.

## Legacy firmware corrections

`ESP Code/bot_annie2` now has proportional PWM, correct ENA-right/ENB-left mapping, the same positive-left convention as Python, strict JSON/range checking, a two-second maximum duration, immediate HTTP acceptance and nonblocking move timing. The old automatic resend path is removed from `mind.py`. A keyed `/stop` endpoint is available in the legacy web UI.

It requires `local_config.h` copied from its example, unique Wi-Fi/password/key settings, ArduinoJson 7.4.3 and MD_MAX72XX 3.5.1. Placeholder keys are rejected. This source has no range interlock and **bench motion is disabled by default** (`ANNIE_LEGACY_ENABLE_MOTION=0`). It is not the normal physical-control path. Firmware CI compiles both disabled/enabled bench variants, but compilation does not validate motor wiring or safety.

Keep using `annie_guarded` for sensor-gated physical tests. The two sketches have different pin usage: do not connect the old eyes to the guarded sketch's I2C sensor pins. Authentication is a local-network key, not TLS.

## Delete and retention

Observe exposes deletion with confirmation and a preview of age-based cleanup. Deleting a parent also deletes its crops and ratings; learned ranking is invalidated, and event image links are cleared. Event logs remain. Deletion never follows an image path outside the store's image directory.

Automatic cleanup is **opt-in**: set `ANNIE_RETENTION_DAYS=30` before launch to prune old observations whenever new ones are written. Leave it unset to retain memories indefinitely. Do not enable it on a dataset you need to preserve for evaluation without first keeping a copy.
