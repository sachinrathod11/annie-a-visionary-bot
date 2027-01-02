# Annie Bot – Architecture Overview

## Visual-memory extension

The current CUDA profile adds `robotics/`: latest-frame capture → YOLO detection → scene-change gate → bounded memory writer (frame + object crops). A separate control worker checks sensor/perception freshness and clearance; the LLM cannot authorize motor output. `robotics/control.py` is a pure controller, `transport.py` supports explicit simulation and guarded ESP telemetry, and `runtime.py` coordinates the workers. Robot events link to observation evidence in SQLite. See [the hardware and RTX 3050 guide](docs/RTX3050_ROBOT.md).

`visual_memory/jobs.py` prepares the encoder and handles background observation/streamed-answer tasks. `answers.py` supports Ollama and OpenAI-compatible local servers; an optional snapshot VLM is independent of control. `ESP Code/annie_guarded/` is a separate, nonblocking range-gated firmware; the legacy sketch and eyes are retained, with different pin usage documented in the guide.

```text
Photo / webcam → OpenCLIP image embedding → SQLite + saved JPEG evidence
Typed question → OpenCLIP text embedding → cosine retrieval → optional ridge reranking
                                                              ↓
                       existing Ollama Annie/Mistral model ← retrieved records
                                      ↓
                       laptop text answer + evidence images
                                      ↓
                         user relevance ratings → regression training
```

`vision_app.py` is the laptop interface. `visual_memory/capture.py` periodically captures frames. `store.py` persists observations and feedback. `retrieval.py` searches them; `learning.py` trains a relevance scorer; `answers.py` sends evidence to Ollama. `config.py` shares the existing LLM model name across the voice controller and memory app. No visual-memory component sends motor commands. See [setup, evaluation and limitations](docs/VISUAL_MEMORY.md).

## High-level flow

Mic / typed input → fixed command router → interruptible motion/session worker
                              ↓ chat/shape only
                    LLM with bounded history → streamed text / optional Piper

Voice `what do you see?` reads the same live camera snapshot. Simple moves/stop/exit never depend on LLM formatting. Shapes are validated simulation plans. Physical requests remain subject to guarded range/perception policy.

## Core files

- mind.py
  - Import-safe CLI; simulation by default
  - Delegates listening/conversation/motion to `voice/`

- functions.py
  - listen(): speech-to-text
  - speak(): text-to-speech
  - Lazy `get_whisper_model()` / in-memory `transcribe_audio()`

## Protocol boundary
- `robotics/transport.py` talks to authenticated guarded `/motion`, `/stop`, `/arm` and `/status` endpoints.
- The separate legacy eyes sketch uses keyed `/twist` for bench testing and is disabled by default.
- The default voice entry point does not retry uncertain moves or send raw LLM replies to a motor endpoint.

## Good areas for beginners
- improving prompt
- improving speech filters
- adding logging
- improving error handling

## 📁 Project Structure

```text
bot-annie/
├── mind.py              # Main control loop
├── functions.py         # Speech, TTS, ESP communication
├── perf_test.py         # Performance benchmarking script
├── ARCHITECTURE.md      # System architecture & code overview
├── CONTRIBUTING.md      # Contribution rules & guidelines
├── README.md            # Project overview & setup
├── requirements.txt     # Python dependencies
├── .gitignore           # Git ignore rules
├── ESP Code/            # ESP8266 / ESP32 firmware
├── piper/               # (ignored) Piper TTS binary
├── piper-voices/        # (ignored) Piper voice models
├── models/              # LLM / STT models (if any)
├── log/                 # Logs
└── __pycache__/         # Python cache (ignored)

```
## 🔧 functions.py – Core Utilities

This file contains reusable helper functions.

### Speech functions
- `listen()`
  - Records audio from microphone
  - Converts speech to text using Whisper

- `speak(text)`
  - Converts text to speech using Piper
  - Plays audio using sounddevice

### Motion / ESP functions
- `voice.agent.MotionWorker` handles cancellable command sequences and simulation.
- `robotics.runtime.RobotSession` enforces task leases and sensor/camera freshness.
- `functions.twist()` is a bounded simulation compatibility helper only.

### Speech filtering
- `speak()` filters text before optional TTS; audio failure does not make the LLM a motor controller.
