# Annie — A Visionary Bot

**Reliability update:** simple voice commands now use fixed rules, stop interrupts motion/chat, and voice can read the active camera session. GPU memory has dtype checks/CPU recovery; photo search also uses notes/detector labels. See [the audit fixes and exact retest steps](docs/RELIABILITY_AUDIT.md). These changes require local GPU/microphone validation; physical turns remain restricted by sensor coverage.

This fork extends Annie with **live object detection**, **persistent visual memory**, **retrieval-augmented answers**, and a **feedback-trained regression ranker**. It targets CUDA gaming laptops, with a conservative RTX 3050 profile. Background workers keep perception, memory writing and language generation separate.

Start with the [RTX 3050 setup, robot demonstration and hardware guide](docs/RTX3050_ROBOT.md). The earlier [memory-only/Mac guide](docs/VISUAL_MEMORY.md) remains available. The original robotics and voice project is described below.

```bash
python -m pip install -r requirements-robot.txt
ollama pull qwen2.5:3b
python -m streamlit run vision_app.py
```

Install CUDA-enabled PyTorch first as described in the guide. Initial use downloads CLIP and detector weights. The UI provides **Observe**, **Recall**, **Feedback & learning**, and **Live robot**. Live robot uses simulated motors/range by default. Guarded ESP8266 firmware enables sensor-gated forward pulses; physical turning remains blocked with forward-only sensing. Memory evidence returns candidate matches, not verified identity/current whereabouts. Private data stays under ignored `data/`.

The original Annie robot and speech system are upstream work; this fork adds perception, memory, feedback ranking and guarded control. `bot_annie` remains an optional LLM; the fast profile defaults to `qwen2.5:3b`. No detector, model or simulation result guarantees collision-free behavior.

---

# Original Annie Bot

**Annie** is a playful, voice-controlled differential-drive robot powered by **local LLMs**.  
She listens to you, talks back using offline text-to-speech, and moves around by sending motion commands to an ESP-based robot.  
If the ESP is unavailable, Annie continues running without crashing.

The “brain” of Annie is a locally hosted Ollama model (`bot_annie`) that generates:
- conversational responses
- motion commands in the format:

```
[linear_velocity, angular_velocity, duration]
```

---

## ✨ Features

- 🎤 **Voice-controlled**  
  Offline speech recognition using Whisper (`faster-whisper`).

- 🔊 **Speaks back locally**  
  Uses **Piper TTS** (fully offline, no cloud APIs).

- 🛞 **Robot movement**  
  Sends motion commands to an ESP8266 / ESP32 over Wi-Fi.

- 🧠 **Local LLM reasoning**  
  Powered by Ollama — no OpenAI, no internet required after setup.

- 🔌 **Graceful fallback**  
  If the ESP is unreachable, Annie continues running without crashing.

- 🖥️ **Cross-platform**  
  Works on **Linux** and **Windows** (minor audio setup differences).

---

## 📦 Requirements Overview

Annie has **three kinds of dependencies**:

1. Python libraries (installed via `pip`)
2. System / audio libraries (installed via OS package manager)
3. External binaries (manual install)

---

## 🐍 Python Dependencies (Linux & Windows)

Create and activate a virtual environment (recommended):

```bash
python -m venv .venv
```

### Linux
```bash
source .venv/bin/activate
```

### Windows (PowerShell)
```powershell
.venv\Scripts\Activate.ps1
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

---

## 🔊 System / Audio Dependencies

### 🐧 Linux (Required)

```bash
sudo apt update
sudo apt install -y \
    libportaudio2 \
    portaudio19-dev \
    libportaudiocpp0
```

### 🪟 Windows

No manual system packages are required.
### Windows Audio Notes

- Make sure your microphone is enabled:
  - Settings → Privacy → Microphone
  - Allow apps to access microphone

- If audio playback fails, install:
  - Microsoft Visual C++ Redistributable (x64)

No additional system libraries are required on Windows.

---

## 🔊 Piper TTS (Optional: `--speak`)

Download Piper manually from:  
https://github.com/rhasspy/piper/releases

Place the extracted `piper/` directory inside the project root.

---

## 🎙️ Piper Voice Models (Optional: `--speak`)

Download a voice model from:  
https://github.com/rhasspy/piper/blob/master/VOICES.md

Place it in:

```
piper-voices/
```

---

## 🧠 Ollama Model Setup

```bash
cd models
ollama pull mistral
ollama create bot_annie -f ./bot_annie.modelfile
```

---

## 🚀 Running Annie

```bash
python mind.py
```

This now starts microphone input with text output and simulated motion. Use `python mind.py --text` for typed commands, `--camera 0` to share live vision, and `--speak` for optional Piper output. Physical operation requires explicit `--real`, guarded firmware, valid sensor data and arming. See the reliability guide before connecting hardware.

---

## 📡 ESP Setup

Copy the chosen sketch's `local_config.example.h` to ignored `local_config.h`. Set unique Wi-Fi credentials and a robot key; there is no published shared password. Use `annie_guarded` for sensor-gated operation. The legacy `bot_annie2` sketch is bench-only with motion disabled by default.

---

## ⏹ Stopping Annie

Use `stop` to latch the application stop, `/bye` to stop and exit, or `CTRL + C` to close the program. Do not use process suspension (`CTRL + Z`) as a stop mechanism. Voice stop includes recognition latency; use the physical emergency/power stop when needed.

---

## 🛠 Credits

- faster-whisper
- Piper TTS
- Ollama
