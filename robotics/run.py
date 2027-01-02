"""Local live perception with simulation by default; UI is vision_app.py."""
import argparse
import json
import os
import time

from visual_memory.config import MEMORY_DIR
from visual_memory.jobs import get_encoder
from .perception import YoloDetector
from .runtime import RobotSession
from .transport import GuardedESP, SimulatedRobot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="0", help="Local index, video file or stream URL")
    parser.add_argument("--location", required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--memory-dir", default=MEMORY_DIR)
    parser.add_argument("--real", action="store_true", help="Use guarded firmware; otherwise no hardware is contacted")
    parser.add_argument("--host", default="http://192.168.4.1")
    parser.add_argument("--clearance", type=float, default=.45)
    args = parser.parse_args()
    robot = GuardedESP(args.host, os.getenv("ANNIE_ROBOT_KEY", "")) if args.real else SimulatedRobot()
    camera = int(args.camera) if args.camera.isdecimal() else args.camera
    session = RobotSession(args.memory_dir, get_encoder, lambda: YoloDetector(args.device),
                           robot, args.location, camera, args.clearance).start()
    print("REAL ROBOT, DISARMED" if args.real else "SIMULATION — no motor hardware")
    print("This CLI observes only. Use the Live robot tab to explicitly arm/request short movements.")
    try:
        while not session.halt.is_set():
            session.touch()
            state = session.snapshot()
            print(json.dumps({key: state.get(key) for key in (
                "status", "summary", "reason", "range_m", "detector_ms", "memory_ms", "saved", "errors"
            )}), flush=True)
            time.sleep(.5)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


if __name__ == "__main__":
    main()
