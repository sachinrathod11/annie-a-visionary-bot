"""Periodically remember frames from a camera attached to the running computer."""
import argparse
import time

from PIL import Image

from .config import MEMORY_DIR
from .encoder import ClipEncoder
from .store import MemoryStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--location", required=True, help="Manual room/location label")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--memory-dir", default=MEMORY_DIR)
    args = parser.parse_args()
    if args.interval < 1 or not args.location.strip():
        parser.error("Use an interval >= 1 second and a nonempty location.")
    import cv2

    encoder, store = ClipEncoder(), MemoryStore(args.memory_dir)
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError("Cannot open camera. Check macOS Camera permissions and camera index.")
        print("Recording observations. Location is manually assigned. Press Ctrl+C to stop.")
        next_capture = 0
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames.")
            # Read continuously so capture backends do not return stale buffered frames.
            if time.monotonic() >= next_capture:
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.thumbnail((1600, 1600))
                row, created = store.add(image, encoder.image(image), encoder.model_id, args.location)
                print("Saved" if created else "Skipped duplicate", row["observed_at"], flush=True)
                next_capture = time.monotonic() + args.interval
            time.sleep(0.03)
    except KeyboardInterrupt:
        print("Capture stopped.")
    finally:
        camera.release()


if __name__ == "__main__":
    main()
