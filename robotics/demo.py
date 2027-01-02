"""Deterministic controller simulation, NOT a vision/model/physical-robot benchmark."""
import argparse
import json

from visual_memory.store import MemoryStore
from .control import RangeReading, SafetyController
from .perception import Detection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-dir", default="data/control-simulation")
    args = parser.parse_args()
    store, controller = MemoryStore(args.memory_dir), SafetyController()
    chair = Detection("chair", .9, (.7, .1, .95, .9))
    centered = Detection("chair", .9, (.4, .1, .6, .9))
    cases = [
        ("clear forward", "forward", [chair], 1.0, True, "front", 0),
        ("obstacle, label may be unknown", "forward", [], .25, True, "front", 0),
        ("sensor unavailable", "forward", [chair], None, False, "front", 0),
        ("face target with simulated surround clearance", "face", [chair], 1.0, True, "surround", 0),
        ("target centered", "face", [centered], 1.0, True, "surround", 0),
        ("stale camera", "forward", [chair], 1.0, True, "front", 2),
    ]
    print("SIMULATION ONLY — scripted detections and range readings, no neural model or motors.")
    for label, task, detections, distance, valid, coverage, age in cases:
        decision = controller.decide(task, "chair", detections, 10-age,
            RangeReading(distance, 10, valid, coverage), 10, armed=True)
        payload = {"scenario": label, "simulated": True, **decision.record(),
                   "unassociated_range_m": distance, "detections": [d.record() for d in detections]}
        store.event("controller_simulation", payload)
        print(json.dumps(payload))


if __name__ == "__main__":
    main()
