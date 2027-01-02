"""Guarded firmware protocol. Legacy /twist is deliberately unsupported here."""
import json
import math
from threading import Lock
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from .control import RangeReading


class SimulatedRobot:
    simulated = True

    def __init__(self):
        self.distance = 1.0
        self.armed = False
        self.estop = False
        self.commands = []
        self.lock = Lock()

    def arm(self):
        with self.lock:
            if self.estop:
                raise RuntimeError("Reset the emergency latch before arming.")
            self.armed = True

    def reset(self):
        with self.lock:
            self.estop, self.armed = False, False

    def stop(self, emergency=False):
        with self.lock:
            self.commands.append({"linear": 0, "angular": 0, "reason": "stop"})
            if emergency:
                self.estop, self.armed = True, False

    def reading(self):
        with self.lock:
            return RangeReading(self.distance, time.monotonic(), True, "surround")

    def send(self, decision):
        with self.lock:
            if not self.armed or self.estop:
                raise RuntimeError("Simulated motor interlock is closed.")
            self.commands.append(decision.record())
            self.commands = self.commands[-100:]


class GuardedESP:
    simulated = False

    def __init__(self, host, key):
        if not host.startswith("http://") or len(key) < 16:
            raise ValueError("Real ESP needs an http:// host and a key of at least 16 characters.")
        self.host, self.key = host.rstrip("/"), key
        self.armed, self.estop = False, False
        self.last_status = {}

    def request(self, path, payload=None):
        request = Request(self.host + path,
                          None if payload is None else json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json", "X-Annie-Key": self.key})
        # No motion retries: an uncertain response must not repeat an action.
        with urlopen(request, timeout=.25) as response:
            return json.load(response)

    def reading(self):
        started = time.monotonic()
        status = self.request("/status")
        if status.get("protocol") != "annie-guard-v1":
            raise RuntimeError("Install the guarded firmware before enabling real robot control.")
        self.last_status = status
        self.armed, self.estop = bool(status.get("armed")), bool(status.get("estop"))
        age = float(status.get("range_age_ms", 1e9)) / 1000
        value = status.get("range_m")
        valid = bool(status.get("range_valid")) and math.isfinite(age) and age >= 0
        # Request start is conservative: network transit cannot make old data look newer.
        return RangeReading(float(value) if value is not None else None, started - age,
                            valid, status.get("coverage", "front"))

    def arm(self):
        result = self.request("/arm", {})
        self.armed = bool(result.get("armed"))
        self.estop = bool(result.get("estop"))
        if not self.armed:
            raise RuntimeError("ESP refused arming: check sensor, clearance, key and emergency-stop state.")

    def reset(self):
        result = self.request("/reset", {})
        self.armed, self.estop = bool(result.get("armed")), bool(result.get("estop"))

    def stop(self, emergency=False):
        self.request("/stop", {"emergency": emergency})
        if emergency:
            self.estop, self.armed = True, False

    def send(self, decision):
        self.request("/motion", {"id": uuid4().hex, "linear": decision.linear,
                                  "angular": decision.angular, "duration": decision.duration})
