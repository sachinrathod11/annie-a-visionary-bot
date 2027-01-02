"""Optional audio helpers. Imports never open devices or download models."""
from functools import lru_cache
import os
from pathlib import Path
import platform
import re
import subprocess
from threading import Event, Lock
import time
import numpy as np


class SimpleTwist:
    def __init__(self):
        self.linear = type("vec", (), {"x": 0., "y": 0., "z": 0.})()
        self.angular = type("vec", (), {"x": 0., "y": 0., "z": 0.})()


MESSAGE = SimpleTwist()
_tts_lock, _tts_process = Lock(), None


@lru_cache(maxsize=1)
def get_whisper_model():
    from faster_whisper import WhisperModel
    device = os.getenv("ANNIE_WHISPER_DEVICE", "cpu")
    return WhisperModel("small.en", device=device,
        compute_type=os.getenv("ANNIE_WHISPER_COMPUTE", "float16" if device == "cuda" else "int8"),
        download_root=os.getenv("ANNIE_SPEECH_CACHE", "data/speech-models"))


def transcribe_audio(audio, samplerate=16000):
    if samplerate != 16000:
        raise ValueError("Speech audio must be sampled at 16 kHz.")
    samples = np.asarray(audio).flatten()
    samples = samples.astype(np.float32) / 32768 if samples.dtype.kind in "iu" else samples.astype(np.float32)
    if not len(samples) or not np.isfinite(samples).all() or np.max(np.abs(samples)) < 1e-7:
        return ""
    if os.getenv("ANNIE_NOISE_REDUCTION", "1") == "1":
        import noisereduce as nr
        samples = nr.reduce_noise(y=samples, sr=samplerate)
    samples = np.clip(np.nan_to_num(samples), -1, 1).astype(np.float32)
    segments, _ = get_whisper_model().transcribe(samples, language="en")
    return " ".join(segment.text for segment in segments).strip()


def idle():
    MESSAGE.linear.x = MESSAGE.angular.z = 0.


def twist(x, z, duration, stop_event=None):
    """Bounded simulation compatibility helper; never contacts hardware."""
    if not 0 <= duration <= 5:
        raise ValueError("Simulation duration must be between zero and five seconds.")
    MESSAGE.linear.x, MESSAGE.angular.z = x, z
    try:
        (stop_event or Event()).wait(duration)
    finally:
        idle()


def play_beep(frequency=880, duration=.15, samplerate=16000):
    import sounddevice as sd
    t = np.arange(int(duration * samplerate)) / samplerate
    sd.play(.3 * np.sin(2 * np.pi * frequency * t), samplerate)
    sd.wait()


def listen(show=True):
    """One utterance ending after a pause, not a fixed five-second recording."""
    import sounddevice as sd
    from voice.audio import Segmenter
    segmenter, ready, captured = Segmenter(), Event(), []
    def callback(indata, frames, timing, status):
        utterance = segmenter.feed(indata[:, 0].copy())
        if utterance is not None and not captured:
            captured.append(utterance)
            ready.set()
    with sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=640, callback=callback):
        ready.wait(12)
    text = transcribe_audio(captured[0]) if captured else ""
    if show and text:
        print("YOU:", text)
    return text


def cancel_speech():
    with _tts_lock:
        if _tts_process is not None and _tts_process.poll() is None:
            _tts_process.terminate()
    try:
        import sounddevice as sd
        sd.stop()
    except (ImportError, OSError):
        pass


def speak(text, stop_event=None):
    global _tts_process
    import sounddevice as sd
    stop_event = stop_event or Event()
    filtered = re.sub(r"[^a-zA-Z0-9 .,!?\'\"]", "", text)
    if not filtered.strip() or stop_event.is_set():
        return
    binary = Path("piper/piper.exe" if platform.system() == "Windows" else "piper/piper").resolve()
    model = os.getenv("ANNIE_PIPER_MODEL", "piper-voices/en_US-hfc_female-medium.onnx")
    process = subprocess.Popen([str(binary), "--model", model, "--output-raw"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    with _tts_lock:
        _tts_process = process
    try:
        if stop_event.is_set():
            process.terminate()
            return
        audio, error = process.communicate(filtered.encode(), timeout=30)
        if process.returncode and not stop_event.is_set():
            raise RuntimeError("Piper failed: " + error.decode(errors="replace")[:300])
        if stop_event.is_set():
            return
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.float32) / 32768
        sd.play(samples, samplerate=22050)
        until = time.monotonic() + len(samples) / 22050
        while time.monotonic() < until and not stop_event.wait(.02):
            pass
        if stop_event.is_set():
            sd.stop()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        with _tts_lock:
            if _tts_process is process:
                _tts_process = None
