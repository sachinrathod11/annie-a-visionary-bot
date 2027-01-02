"""Small closed-vocabulary detector; unknown objects still require range sensing."""
from dataclasses import asdict, dataclass
import os
from pathlib import Path
from threading import Lock


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple  # normalized x1,y1,x2,y2

    @property
    def center_error(self):
        return self.box[0] + self.box[2] - 1.0

    def record(self):
        return asdict(self)


class YoloDetector:
    def __init__(self, device="auto", weights="data/model-cache/yolo11n.pt"):
        os.environ.setdefault("YOLO_CONFIG_DIR", "data/ultralytics")
        import torch
        from ultralytics import YOLO

        self.device = ("0" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        if self.device == "cuda":
            self.device = "0"
        Path(weights).parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(weights)
        self.lock = Lock()

    def detect(self, image):
        with self.lock:
            result = self.model.predict(image, device=self.device, imgsz=416, conf=.45,
                                        half=self.device not in ("cpu", "mps"), verbose=False)[0]
        return [Detection(result.names[int(box.cls.item())], float(box.conf.item()),
                          tuple(float(v) for v in box.xyxyn[0].tolist())) for box in result.boxes]


def scene_summary(detections):
    if not detections:
        return "No supported object class detected. This does not establish a clear path."
    descriptions = []
    for item in detections:
        position = "left" if item.center_error < -.2 else "right" if item.center_error > .2 else "center"
        descriptions.append(f"{item.label} ({position}, detector score {item.confidence:.2f})")
    return "; ".join(descriptions)
