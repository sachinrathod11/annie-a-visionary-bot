"""Pause-based capture independent of chat/motion. No acoustic wake model."""
from collections import deque
import queue
from threading import Event, Thread, Lock
import numpy as np


class Segmenter:
    def __init__(self, samplerate=16000, threshold=300, pause=.55, maximum=8):
        self.samplerate, self.threshold, self.pause, self.maximum = samplerate, threshold, pause, maximum
        self.pre = deque(maxlen=5)
        self.chunks = []
        self.quiet, self.length, self.voiced = 0, 0, 0

    def feed(self, chunk):
        chunk = np.asarray(chunk, dtype=np.int16)
        seconds = len(chunk) / self.samplerate
        loud = float(np.sqrt(np.mean(chunk.astype(np.float32)**2))) >= self.threshold
        if not self.chunks:
            self.pre.append(chunk)
            if not loud:
                return None
            self.chunks = list(self.pre)
        else:
            self.chunks.append(chunk)
        self.length += seconds
        self.voiced += seconds if loud else 0
        self.quiet = 0 if loud else self.quiet + seconds
        if self.quiet >= self.pause or self.length >= self.maximum:
            result = np.concatenate(self.chunks) if self.voiced >= .16 else None
            self.pre.clear()
            self.chunks, self.quiet, self.length, self.voiced = [], 0, 0, 0
            return result
        return None


class MicrophoneListener:
    def __init__(self, agent):
        self.agent, self.halt = agent, Event()
        self.pending = queue.Queue(maxsize=2)
        self.segmenter = Segmenter()
        self.stream, self.thread = None, None
        self.status = "not started"

    def start(self):
        import sounddevice as sd
        self.stream = sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=640,
                                     callback=self._audio)
        self.stream.start()
        self.thread = Thread(target=self._transcribe, daemon=True, name="annie-listener")
        self.thread.start()
        return self

    def _audio(self, indata, frames, timing, status):
        utterance = self.segmenter.feed(indata[:, 0].copy())
        if utterance is None:
            return
        try:
            self.pending.put_nowait(utterance)
        except queue.Full:
            try:
                self.pending.get_nowait()
            except queue.Empty:
                pass
            self.pending.put_nowait(utterance)

    def _transcribe(self):
        try:
            from functions import get_whisper_model, transcribe_audio
            self.status = "preparing local speech model"
            get_whisper_model()
            self.status = "listening"
            while not self.halt.is_set():
                try:
                    audio = self.pending.get(timeout=.1)
                except queue.Empty:
                    continue
                text = transcribe_audio(audio)
                if text and not self.halt.is_set():
                    self.agent.submit(text)
        except Exception as error:
            self.status = "speech unavailable: " + str(error)

    def close(self):
        self.halt.set()
        if self.stream:
            self.stream.stop()
            self.stream.close()
        if self.thread:
            self.thread.join(timeout=1)


class SpeechWorker:
    def __init__(self):
        self.pending = queue.Queue(maxsize=4)
        self.halt, self.cancel_event = Event(), Event()
        self.lock, self.epoch = Lock(), 0
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def submit(self, text):
        with self.lock:
            try:
                self.pending.put_nowait((text, self.epoch))
            except queue.Full:
                pass

    def cancel(self):
        from functions import cancel_speech
        with self.lock:
            self.epoch += 1
            self.cancel_event.set()
            while not self.pending.empty():
                try:
                    self.pending.get_nowait()
                except queue.Empty:
                    break
        cancel_speech()

    def _run(self):
        from functions import speak
        while not self.halt.is_set():
            try:
                text, epoch = self.pending.get(timeout=.1)
            except queue.Empty:
                continue
            with self.lock:
                if epoch != self.epoch:
                    continue
                self.cancel_event = Event()
                cancellation = self.cancel_event
            try:
                speak(text, cancellation)
            except Exception as error:
                print("Speech output unavailable:", error)

    def close(self):
        self.halt.set()
        self.cancel()
        self.thread.join(timeout=1)
