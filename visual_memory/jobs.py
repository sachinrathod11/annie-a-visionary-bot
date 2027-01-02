"""Background observation encoding without a queue of obsolete camera frames."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from threading import Lock
import time

from .encoder import ClipEncoder
from .config import EMBEDDING_ID
from .store import MemoryStore


_encoder_lock = Lock()


@lru_cache(maxsize=1)
def _encoder():
    return ClipEncoder()


def get_encoder():
    with _encoder_lock:
        return _encoder()


def prepare_encoder():
    from PIL import Image
    enc = get_encoder()
    enc.image(Image.new("RGB", (224, 224)))
    return enc.device


@lru_cache(maxsize=1)
def executor():
    return ThreadPoolExecutor(max_workers=2, thread_name_prefix="annie-ui")


def remember(directory, image, location, note, force=False):
    started = time.perf_counter()
    store = MemoryStore(directory)
    duplicate = None if force else store.identical_recent(image, EMBEDDING_ID, location, note)
    if duplicate:
        return duplicate, False, (time.perf_counter() - started) * 1000
    enc = get_encoder()
    row, created = store.add(image, enc.image(image), enc.model_id,
                                             location, note, dedup_seconds=0 if force else 60)
    return row, created, (time.perf_counter() - started) * 1000


class Generation:
    def __init__(self, function, *args, **kwargs):
        self.lock = Lock()
        self.text, self.error, self.done = "", None, False
        self.future = executor().submit(self._run, function, args, kwargs)

    def _run(self, function, args, kwargs):
        try:
            result = function(*args, **kwargs, on_token=self._append)
            with self.lock:
                self.text = result
        except Exception as error:
            with self.lock:
                self.error = str(error)
        finally:
            with self.lock:
                self.done = True

    def _append(self, text):
        with self.lock:
            self.text += text

    def snapshot(self):
        with self.lock:
            return self.text, self.error, self.done
