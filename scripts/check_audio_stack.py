"""Fresh-install import/preprocessing check; no acoustic accuracy or microphone test."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import av
import ctranslate2
import faster_whisper
import librosa
import noisereduce
import numba
import numpy as np
import sounddevice as sd

import functions


def main():
    assert functions.get_whisper_model.cache_info().currsize == 0
    assert functions.transcribe_audio(np.zeros(16000, dtype=np.int16)) == ""
    audio = np.random.default_rng(42).normal(0, 1000, 16000).astype(np.int16)
    with patch("functions.get_whisper_model") as model:
        model.return_value.transcribe.return_value = ([SimpleNamespace(text="/bye")], None)
        assert functions.transcribe_audio(audio) == "/bye"
        samples = model.return_value.transcribe.call_args.args[0]
        assert np.isfinite(samples).all() and samples.dtype == np.float32
    try:
        devices = len(sd.query_devices())
    except sd.PortAudioError:
        devices = None
    print(json.dumps({"speech_imports": "passed", "preprocessing": "passed",
        "portaudio": sd.get_portaudio_version()[0], "audio_device_count": devices,
        "note": "Transcription mocked; microphone access, STT accuracy and end-to-end latency unverified."}))


if __name__ == "__main__":
    main()
