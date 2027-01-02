"""A latest-value slot and cheap scene-change check, before neural inference."""
from dataclasses import dataclass
from threading import Condition

import numpy as np


@dataclass(frozen=True)
class Frame:
    sequence: int
    captured_at: float
    image: object


class LatestFrame:
    def __init__(self):
        self.condition = Condition()
        self.value = None

    def put(self, value):
        with self.condition:
            self.value = value
            self.condition.notify_all()

    def after(self, sequence, timeout=.1):
        with self.condition:
            self.condition.wait_for(lambda: self.value is not None and self.value.sequence > sequence,
                                    timeout=timeout)
            return self.value if self.value is not None and self.value.sequence > sequence else None


class SceneGate:
    def __init__(self, minimum_interval=2.0, maximum_interval=30.0, threshold=5.0):
        self.minimum = minimum_interval
        self.maximum = maximum_interval
        self.threshold = threshold
        self.thumbnail = None
        self.last_at = float("-inf")

    def useful(self, image, now, force=False):
        thumb = np.asarray(image.convert("RGB").resize((32, 24)), dtype=np.float32)
        elapsed = now - self.last_at
        changed = self.thumbnail is None or np.mean(np.abs(thumb - self.thumbnail)) >= self.threshold
        accept = force or elapsed >= self.maximum or (elapsed >= self.minimum and changed)
        if accept:
            self.thumbnail, self.last_at = thumb, now
        return accept
