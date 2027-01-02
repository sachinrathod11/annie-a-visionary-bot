# Annie perception and robot control — RTX 3050 profile

For the voice/GPU/search audit fixes, updated entry point and pinned speech installation, see [Reliability audit and retest](RELIABILITY_AUDIT.md). The voice entry point defaults to simulation; the old `/twist` sender no longer runs there.

The target is a gaming laptop/PC with an NVIDIA RTX 3050, including its 4 GB VRAM variant. The software selects CUDA when available and keeps the primary models small. Actual latency and VRAM headroom must be measured on that machine; CPU verification is not an RTX benchmark.

## What this version does

- Continuously detects supported objects with YOLO11n at a 416-pixel inference size. Capture, detection, memory writing and control run in separate workers. Pending frames are replaced instead of queued indefinitely.
- Checks a cheap RGB scene-change thumbnail before embedding a camera frame. Saves a full-frame embedding and at most two object-crop embeddings for better small-object retrieval.
- Shows retrieved evidence immediately and streams the language explanation in the background. Manual image observation is also a background job. Use **Prepare memory encoder** once before a demo to download/load/warm the model explicitly.
- Offers a smaller default text model (`qwen2.5:3b`), the original `bot_annie` model as an option, and an optional snapshot VLM (`qwen2.5vl:3b`). It supports Ollama or an OpenAI-compatible local server, such as a correctly configured llama.cpp server.
- Makes deterministic bounded forward/centering decisions, records action/range/detection events, and links event images to persistent visual memory. Regression still learns retrieval relevance from ratings.
- Includes separate guarded ESP8266 firmware with local duration/range/stop interlocks. Real movement never defaults to simulated sensor clearance.

This is not a complete autonomous navigation system. It does not reconstruct a map, identify every object, avoid every collision, measure distance from RGB images, or prove a particular object is still at its last observed location.

## Setup on Windows or Linux

Use Python 3.11 or 3.12. In the fork, on branch `feature/robot-perception`:

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` in Linux. Install **CUDA-enabled PyTorch and torchvision** using the command selected for your OS/driver at <https://pytorch.org/get-started/locally/>. Then:

```bash
python -m pip install -r requirements-robot.txt
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
ollama pull qwen2.5:3b
python -m streamlit run vision_app.py
```

Open Ollama before starting generation. A false CUDA result means you are testing CPU behavior; resolve the driver/PyTorch installation before expecting GPU performance. Set `ANNIE_DEVICE=cuda` to require CUDA instead of silently using CPU. The UI's Detector device selector controls YOLO; CLIP's device is set with `ANNIE_DEVICE` before starting Python.

For example, PowerShell:

```powershell
$env:ANNIE_DEVICE="cuda"
$env:ANNIE_LLM_MODEL="qwen2.5:3b"
python -m streamlit run vision_app.py
```

Or Linux:

```bash
export ANNIE_DEVICE=cuda
export ANNIE_LLM_MODEL=qwen2.5:3b
python -m streamlit run vision_app.py
```

Initial CLIP/YOLO downloads require internet. Weights and private images stay under ignored `data/`. CLIP uses fp16 on CUDA, fp32 on CPU, and a bounded three-image batch. The language request limits context/output and asks Ollama to unload the model afterward (`keep_alive=0`). That reduces persistent VRAM use but adds model-loading latency on later requests; benchmark the tradeoff. If memory is tight, set `ANNIE_DEVICE=cpu` for CLIP and keep the detector on CUDA through the Live robot selector. This also avoids a single GPU encoder starving perception during a memory job.

The original persona remains available:

```bash
ollama create bot_annie -f models/bot_annie.modelfile
```

Select `bot_annie` in the UI or set `ANNIE_LLM_MODEL=bot_annie`. No speed/accuracy gain is claimed simply from replacing Ollama: it is an inference runtime, not the model.

The legacy voice controller keeps `bot_annie` as its default through `ANNIE_VOICE_MODEL`. It is a separate entry point and must not control the same robot concurrently with this runtime.

## First demo without motor hardware

1. Prepare the memory encoder and save a few images in **Observe**.
2. Start **Live robot → Simulation** using a locally attached camera. This uses real camera detection and memory, but **all motor commands and distance values are simulated**.
3. Show different supported objects: people, chairs, bags, cups, bottles, etc. The detector is limited to its pretrained classes; absent detections never establish a clear path.
4. Arm simulation and request **Face visible target** with a supported class. Move the camera/target manually to see left/right/centered decisions. Simulation does not physically rotate a camera or implement robot dynamics.
5. Set simulated distance below 0.45 m and request a forward burst. The decision must stop regardless of the visible object label. A new request is required after blocking; it does not automatically resume when the obstacle disappears.
6. Search memories and inspect saved detection/action metadata. Simulated evidence is labeled.

A no-camera, no-model controller trace is also available:

```bash
python -m robotics.demo
```

That trace has **scripted detections and distances** and is only a control-logic demonstration. It must never be presented as real vision or physical obstacle avoidance.

For a background local observation process:

```bash
python -m robotics.run --location "Robotics lab" --device cuda --camera 0
```

`--camera` also accepts a video file or stream URL. End of stream is treated as loss of perception and stops the session. This CLI only observes; arming/movement requests are in the Live robot tab. Do not run the legacy `mind.py` controller against the same robot concurrently.

## Optional scene model and alternate local backend

`Live robot → Optional vision-language explanation` sends one current snapshot to a vision-capable model. It runs on demand, never in the control loop. Download the selected model explicitly:

```bash
ollama pull qwen2.5vl:3b
```

A 4 GB GPU may not fit the VLM alongside the other models; CPU offload can be slow. First establish the detector/memory baseline, then measure this optional feature. It is not required for stopping. Keep the text model for quick summaries of detection metadata.

For an OpenAI-compatible local server, set `ANNIE_LLM_BACKEND=openai`, `ANNIE_OPENAI_BASE_URL=http://localhost:8088/v1`, and `ANNIE_LLM_MODEL` to the model name exposed by that server. The UI also has backend selectors. If the server requires a key, set `ANNIE_LLM_API_KEY` in the environment. Vision requests additionally require a server/model that supports image messages. This repository does not bundle or launch a second inference runtime.

## Physical robot prerequisites and guarded firmware

The provided ZIP includes motors/ESP8266 control, but no camera or distance hardware. A camera facing forward must move with the robot. Laptop-camera images from a stationary computer cannot close a robot turning loop.

The included guarded firmware supports an optional **VL53L0X forward time-of-flight sensor**, not an arbitrary depth-camera driver. It reports distance independently of vision. There is no calibrated camera/range association: a range reading must not be described as the exact distance to a named detection.

The ESP8266 already uses many pins. In this guarded sketch:

| Function | GPIO |
|---|---|
| Right enable / left enable | 14 / 12 |
| Right direction | 15 / 13 |
| Left direction | 2 / 0 |
| VL53L0X SDA / SCL | 4 / 5 |
| Emergency input | 16 |

The original LED eyes use pins now assigned to I2C. **Disconnect the original eye wiring when using this sketch.** The legacy eye firmware is retained separately. Verify your board's boot-strapping pins, driver wiring, common ground, and sensor breakout voltage requirements. Never power motors from the ESP's logic supply.

Emergency input requires an external 10k pulldown from GPIO16 to ground and a normally closed switch from GPIO16 to 3.3 V. Opening the switch or breaking the switch wire reads LOW and latches a stop. This is a software input, not a certified power cutoff; provide an accessible motor-power disconnect for bench testing.

1. Install ESP8266 Arduino core 3.1.2, ArduinoJson, and Adafruit VL53L0X in Arduino IDE/CLI.
2. Open `ESP Code/annie_guarded/annie_guarded.ino`.
3. Copy `local_config.example.h` to `local_config.h`; replace the Wi-Fi password and key with unique values. The real key must be at least 16 characters. `local_config.h` is ignored by Git.
4. Set `ANNIE_HAS_VL53L0X=1` **after** wiring/installing the sensor. With no valid sensor, the firmware refuses arming/movement. Placeholder `CHANGE-` keys are rejected.
5. Compile and upload to your board. The original `/twist` endpoint is not supported by this sketch. Movement is nonblocking and limited to 200 ms pulses; firmware checks local range freshness and the physical stop input independently of the laptop.
6. Set the same `ANNIE_ROBOT_KEY` in the laptop environment. Connect to the configured robot Wi-Fi, select **Guarded ESP8266**, verify live telemetry, reset the stop latch if appropriate, then explicitly arm.
7. Start with wheels secured off the ground and motor power within reach. Verify polarity, actual pulse timing, valid/invalid sensor response, emergency input, timeout stop and connection loss before any supervised floor test. Low PWM may not overcome motor friction; calibrate on a stand rather than assuming normalized command values are m/s.

**The included physical firmware permits only bounded forward motion and stopping.** Its single forward sensor cannot establish side/rear clearance, so turning and reversing are rejected. The Python centering controller is available in simulation and for a future properly validated surround-clearance transport. Do not change coverage to `surround` just to bypass this restriction. Physical autonomous turning requires additional sensing and a matching firmware/adapter implementation; it is not complete in this release.

The firmware authenticates requests with a key over the robot's local Wi-Fi, which is not transport encryption. Keep it on a controlled local network. Motion requests are not retried. A 32-ID duplicate cache prevents recent duplicates from extending pulses. Commands expire locally; loss of range clearance disarms the firmware and requires explicit rearming. The laptop also checks stale camera/range data, and loss of UI heartbeat stops motion. These are cooperative software safeguards, not a hard real-time safety system or a claim of collision-free operation. Validate worst-case sensor/network I/O delays and provide a motor-power disconnect. A 0.45 m threshold is a configurable starting point, not a measured braking-distance guarantee.

## Measure on the RTX 3050

```bash
python -m robotics.benchmark --image path/to/real_scene.jpg --device cuda --iterations 20
```

This saves p50/p95 detector/image-embedding/query-embedding timings and PyTorch-allocated GPU memory to `data/benchmark.json`. It excludes LLM, camera, network, database and physical stopping; it does not establish object accuracy or whole-system latency. Also measure capture-to-observation time, answer time-to-first-token, false detections, retrieval Recall@3 and stopping behavior on labeled/controlled trials. Keep test questions out of feedback training.

Core tests: `python -m unittest discover -s tests -v`. CI also compile-checks guarded ESP firmware with the sensor both disabled and enabled. Hardware and RTX timing require the actual devices; successful controller simulation is not hardware validation.
