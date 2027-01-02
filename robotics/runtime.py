"""Independent capture, detector, memory and control workers with bounded queues."""
from datetime import datetime, timezone
import json
import queue
import sqlite3
from threading import Event, Lock, Thread
import time

from PIL import Image

from visual_memory.store import MemoryStore
from .control import SafetyController
from .frames import Frame, LatestFrame, SceneGate
from .perception import scene_summary


class RobotSession:
    def __init__(self, directory, encoder_factory, detector_factory, robot, location,
                 camera=0, clearance=.45):
        if not location.strip():
            raise ValueError("A location label is required.")
        self.store = MemoryStore(directory)
        self.encoder_factory, self.detector_factory = encoder_factory, detector_factory
        self.robot, self.location, self.camera_source = robot, location.strip(), camera
        self.controller = SafetyController(clearance_m=clearance)
        self.frames = LatestFrame()
        self.pending = queue.Queue(maxsize=1)
        self.pending_lock = Lock()
        self.halt = Event()
        self.lock = Lock()
        self.task, self.target, self.task_until = "watch", "", 0
        self.last_touch = time.monotonic()
        self.state = {"status": "starting", "simulated": robot.simulated,
                      "reason": "disarmed", "detections": [], "image": None,
                      "frame_at": None, "raw_frames": 0, "saved": 0,
                      "skipped_static": 0, "dropped_memory_jobs": 0, "errors": []}
        self.threads = []

    def start(self):
        for target in (self._capture, self._perceive, self._remember, self._control):
            thread = Thread(target=target, daemon=True, name=f"annie-{target.__name__}")
            self.threads.append(thread)
            thread.start()
        return self

    def touch(self):
        with self.lock:
            self.last_touch = time.monotonic()

    def snapshot(self):
        with self.lock:
            return dict(self.state)

    def update(self, **values):
        with self.lock:
            self.state.update(values)

    def fail(self, error):
        with self.lock:
            self.state["errors"] = [*self.state["errors"][-4:], str(error)]
            self.state["status"] = "error"
        self.halt.set()
        try:
            self.robot.stop(emergency=True)
        except Exception:
            pass  # Device deadline/watchdog is independent of laptop connectivity.

    def close(self):
        self.halt.set()
        self.stop_motion()
        for thread in self.threads:
            thread.join(timeout=1)
        self.update(status="stopped")

    def stop_motion(self):
        with self.lock:
            self.task = "watch"
        try:
            self.robot.stop(emergency=True)
        except Exception as error:
            self.update(stop_error=str(error))

    def command(self, task, target="", duration=None):
        if self.halt.is_set() or task not in ("face", "forward", "backward", "left", "right"):
            raise ValueError("Start a working session and choose a supported motion.")
        if task == "face" and not target.strip():
            raise ValueError("Choose a supported target class.")
        if not self.robot.armed:
            raise ValueError("Arm the robot first.")
        limit = 5 if task == "face" else 2
        duration = limit if duration is None else duration
        if not 0 < duration <= limit:
            raise ValueError("Requested movement duration exceeds the task limit.")
        with self.lock:
            self.task, self.target = task, target.strip()
            # Bounded user request; no indefinitely renewed forward command.
            self.task_until = time.monotonic() + duration

    def _capture(self):
        camera = None
        try:
            import cv2
            camera = cv2.VideoCapture(self.camera_source)
            if not camera.isOpened():
                raise RuntimeError("Cannot open the selected camera/video source on this computer.")
            sequence = 0
            while not self.halt.is_set():
                ok, bgr = camera.read()
                at = time.monotonic()
                if not ok:
                    raise RuntimeError("Camera/video source stopped producing frames.")
                image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image.thumbnail((640, 480))
                sequence += 1
                self.frames.put(Frame(sequence, at, image))
                self.update(raw_frames=sequence)
                self.halt.wait(.01)
        except Exception as error:
            if not self.halt.is_set():
                self.fail(error)
        finally:
            if camera is not None:
                camera.release()

    def _enqueue(self, item):
        with self.pending_lock:
            try:
                previous = self.pending.get_nowait()
            except queue.Empty:
                previous = None
            if previous is not None and previous[2] is not None and item[2] is None:
                # Prefer a pending robot-event image over an ordinary periodic frame.
                item = previous
            elif previous is not None:
                with self.lock:
                    self.state["dropped_memory_jobs"] += 1
            self.pending.put_nowait(item)

    def _perceive(self):
        try:
            detector = self.detector_factory()
            if self.halt.is_set():
                return
            sequence, gate = 0, SceneGate()
            self.update(status="ready")
            while not self.halt.is_set():
                frame = self.frames.after(sequence)
                if frame is None:
                    continue
                sequence = frame.sequence
                started = time.perf_counter()
                detections = detector.detect(frame.image)
                self.update(image=frame.image, detections=detections, frame_at=frame.captured_at,
                            detector_ms=(time.perf_counter() - started) * 1000,
                            summary=scene_summary(detections))
                if gate.useful(frame.image, frame.captured_at):
                    self._enqueue((frame, detections, None))
                else:
                    with self.lock:
                        self.state["skipped_static"] += 1
        except Exception as error:
            self.fail(error)

    def _remember(self):
        # Memory is not a safety sensor. Its failure must not kill camera/control workers.
        try:
            encoder = self.encoder_factory()
            if self.halt.is_set():
                return
            self.update(memory_ready=True, memory_device=getattr(encoder, "device", "unknown"))
            while not self.halt.is_set():
                try:
                    frame, detections, event_id = self.pending.get(timeout=.1)
                except queue.Empty:
                    continue
                started = time.perf_counter()
                with self.lock:
                    decision = self.state.get("decision", {})
                    distance = self.state.get("range_m")
                event_record = None
                if event_id:
                    with self.store.connect() as db:
                        event_record = dict(db.execute("SELECT * FROM robot_events WHERE id=?", (event_id,)).fetchone())
                    event_payload = json.loads(event_record["payload"])
                    decision = event_payload
                    distance = event_payload.get("unassociated_range_m")
                metadata = {"detections": [d.record() for d in detections],
                            "robot_decision": decision, "unassociated_range_m": distance,
                            "simulated": self.robot.simulated, "event_id": event_id}
                if event_record:
                    metadata["event_observed_at"] = event_record["observed_at"]
                # Cap crops to protect VRAM on RTX 3050 4 GB systems.
                crops, crop_detections = [], []
                for detection in sorted(detections, key=lambda d: d.confidence, reverse=True)[:2]:
                    w, h = frame.image.size
                    box = tuple(int(max(0, min(1, value)) * (w if i % 2 == 0 else h))
                                for i, value in enumerate(detection.box))
                    if box[2] > box[0] and box[3] > box[1]:
                        crops.append(frame.image.crop(box))
                        crop_detections.append(detection)
                images = [frame.image, *crops]
                # Small batches, not unbounded accumulation of camera frames.
                vectors = encoder.images(images)
                self.update(memory_device=getattr(encoder, "device", "unknown"),
                            memory_fallback=getattr(encoder, "fallback_reason", None))
                captured_wall = datetime.fromtimestamp(
                    time.time() - max(0, time.monotonic() - frame.captured_at), timezone.utc).isoformat()
                row, created = self.store.add(frame.image, vectors[0], encoder.model_id, self.location,
                    scene_summary(detections), metadata=metadata, observed_at=captured_wall,
                    dedup_seconds=0 if event_id else 60)
                if event_id:
                    with self.store.connect() as db:
                        db.execute("UPDATE robot_events SET observation_id=? WHERE id=?", (row["id"], event_id))
                if created:
                    for crop, detection, vector in zip(crops, crop_detections, vectors[1:]):
                        self.store.add(crop, vector, encoder.model_id, self.location,
                            f"Detector candidate: {detection.label} ({detection.confidence:.2f})",
                            observed_at=captured_wall, metadata={**metadata, "parent_id": row["id"],
                                                               "crop": detection.record()})
                with self.lock:
                    self.state["saved"] += int(created)
                    self.state["memory_ms"] = (time.perf_counter() - started) * 1000
        except Exception as error:
            self.update(memory_ready=False, memory_error=str(error))
            try:
                self.store.event("memory_worker_failed", {"error": str(error), "simulated": self.robot.simulated})
            except sqlite3.Error:
                pass  # State still exposes the error even if the database itself is unavailable.

    def _control(self):
        previous = None
        was_moving = False
        try:
            while not self.halt.is_set():
                now = time.monotonic()
                with self.lock:
                    task, target, until, touched = self.task, self.target, self.task_until, self.last_touch
                    state = dict(self.state)
                if now - touched > 3:
                    self.robot.stop(emergency=True)
                    self.update(reason="operator_heartbeat_lost")
                    if now - touched > 10:
                        self.halt.set()
                    self.halt.wait(.1)
                    continue
                try:
                    reading = self.robot.reading()
                    now = time.monotonic()
                    if now > until:
                        task = "watch"
                    decision = self.controller.decide(task, target, state["detections"],
                        state["frame_at"], reading, now, self.robot.armed, self.robot.estop)
                    if decision.moving:
                        self.robot.send(decision)
                    elif was_moving:
                        self.robot.stop()
                    was_moving = decision.moving
                    self.update(reason=decision.reason, decision=decision.record(),
                                control_at=now,
                                range_m=reading.distance_m, range_valid=reading.valid,
                                range_coverage=reading.coverage, armed=self.robot.armed)
                    if decision.reason != previous:
                        event_id = self.store.event("control_decision", {
                            **decision.record(), "target": target, "simulated": self.robot.simulated,
                            "unassociated_range_m": reading.distance_m,
                            "detections": [d.record() for d in state["detections"]]})
                        if state["image"] is not None and decision.reason in (
                                "obstacle_clearance", "range_unavailable", "stale_perception",
                                "target_centered", "target_lost", "emergency_stop"):
                            self._enqueue((Frame(-1, state["frame_at"], state["image"]),
                                           state["detections"], event_id))
                        previous = decision.reason
                    if not decision.moving and task != "watch":
                        with self.lock:
                            self.task = "watch"  # A fresh user command is required after a block.
                except Exception as error:
                    self.stop_motion()
                    self.update(reason="robot_connection_error", stop_error=str(error))
                self.halt.wait(.1)
        except Exception as error:
            self.fail(error)
        finally:
            try:
                self.robot.stop(emergency=True)
            except Exception:
                pass
