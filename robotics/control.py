"""Pure control decisions. No model-generated number is accepted as a motor command."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class RangeReading:
    distance_m: float | None
    captured_at: float  # local monotonic clock, not a remote wall clock
    valid: bool = False
    coverage: str = "front"


@dataclass(frozen=True)
class Decision:
    linear: float = 0
    angular: float = 0
    duration: float = .15
    reason: str = "observing"

    @property
    def moving(self):
        return self.linear != 0 or self.angular != 0

    def record(self):
        return asdict(self)


class SafetyController:
    def __init__(self, clearance_m=.45, freshness_s=.6, center_tolerance=.12):
        if not .15 <= clearance_m <= 3 or not .1 <= freshness_s <= 1:
            raise ValueError("Invalid clearance or freshness limit.")
        self.clearance = clearance_m
        self.freshness = freshness_s
        self.tolerance = center_tolerance

    def decide(self, task, target, detections, frame_at, reading, now, armed=False, estop=False):
        if estop:
            return Decision(reason="emergency_stop")
        if not armed:
            return Decision(reason="disarmed")
        if task not in ("forward", "face", "left", "right", "backward"):
            return Decision(reason="observing")
        if frame_at is None or not 0 <= now - frame_at <= self.freshness:
            return Decision(reason="stale_perception")
        if (not reading.valid or reading.distance_m is None
                or not math.isfinite(reading.distance_m) or reading.distance_m <= 0
                or not 0 <= now - reading.captured_at <= self.freshness):
            return Decision(reason="range_unavailable")
        if reading.distance_m <= self.clearance:
            return Decision(reason="obstacle_clearance")
        if task == "forward":
            return Decision(linear=.15, reason="forward_burst")
        # A forward-only sensor cannot establish side clearance while rotating.
        if reading.coverage != "surround":
            return Decision(reason="turn_clearance_unavailable")
        if task in ("left", "right"):
            return Decision(angular=.2 if task == "left" else -.2, reason="manual_" + task)
        if task == "backward":
            return Decision(linear=-.15, reason="manual_backward")
        candidates = [d for d in detections if d.label.casefold() == target.casefold()]
        if not candidates:
            return Decision(reason="target_lost")
        candidate = max(candidates, key=lambda item: item.confidence)
        if abs(candidate.center_error) <= self.tolerance:
            return Decision(reason="target_centered")
        # Positive angular convention: left. Image x increases to the right.
        angular = max(-.25, min(.25, -.5 * candidate.center_error))
        return Decision(angular=angular, reason="centering_target")
