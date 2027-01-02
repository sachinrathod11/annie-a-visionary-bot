"""Control invariants and bounded pipelines; no physical hardware is contacted."""
import io
import json
import sqlite3
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from robotics.control import RangeReading, SafetyController
from robotics.frames import Frame, LatestFrame, SceneGate
from robotics.perception import Detection
from robotics.runtime import RobotSession
from robotics.transport import GuardedESP, SimulatedRobot
from visual_memory.answers import chat, describe_scene
from visual_memory.jobs import Generation
from visual_memory.jobs import remember
from visual_memory.config import EMBEDDING_ID
from visual_memory.store import MemoryStore


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.control = SafetyController()
        self.chair = Detection("chair", .9, (.7, .1, .95, .9))

    def decide(self, **changes):
        args = dict(task="forward", target="chair", detections=[self.chair], frame_at=10,
                    reading=RangeReading(1, 10, True), now=10, armed=True, estop=False)
        args.update(changes)
        return self.control.decide(**args)

    def test_disarm_and_estop_override_motion(self):
        self.assertFalse(self.decide(armed=False).moving)
        self.assertEqual(self.decide(estop=True).reason, "emergency_stop")

    def test_unknown_object_still_blocks(self):
        result = self.decide(detections=[], reading=RangeReading(.2, 10, True))
        self.assertEqual(result.reason, "obstacle_clearance")
        self.assertFalse(result.moving)

    def test_invalid_stale_future_and_missing_ranges_block(self):
        for reading in [RangeReading(None, 10), RangeReading(float("nan"), 10, True),
                        RangeReading(-1, 10, True), RangeReading(1, 8, True),
                        RangeReading(1, 11, True), RangeReading(0, 10, True)]:
            self.assertFalse(self.decide(reading=reading).moving)

    def test_stale_or_missing_camera_blocks(self):
        for timestamp in (None, 8, 11):
            self.assertEqual(self.decide(frame_at=timestamp).reason, "stale_perception")

    def test_forward_has_bounded_normalized_drive_and_duration(self):
        result = self.decide()
        self.assertTrue(0 < result.linear <= .2)
        self.assertEqual(result.angular, 0)
        self.assertTrue(0 < result.duration <= .2)

    def test_front_sensor_cannot_authorize_turning(self):
        self.assertEqual(self.decide(task="face").reason, "turn_clearance_unavailable")

    def test_centering_direction_and_target_loss(self):
        reading = RangeReading(1, 10, True, "surround")
        result = self.decide(task="face", reading=reading)
        self.assertLess(result.angular, 0)  # right-side object => right turn
        self.assertEqual(result.linear, 0)
        centered = Detection("chair", .9, (.4, 0, .6, 1))
        self.assertEqual(self.decide(task="face", detections=[centered], reading=reading).reason, "target_centered")
        self.assertEqual(self.decide(task="face", detections=[], reading=reading).reason, "target_lost")


class PipelineTests(unittest.TestCase):
    def test_latest_frame_discards_backlog(self):
        slot = LatestFrame()
        for sequence in range(100):
            slot.put(Frame(sequence, 0, None))
        self.assertEqual(slot.after(-1, timeout=0).sequence, 99)
        self.assertIsNone(slot.after(99, timeout=0))

    def test_identical_manual_observation_skips_model_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(directory)
            image = Image.new("RGB", (32, 32), "red")
            original, _ = store.add(image, [1, 0], EMBEDDING_ID, "Lab", "red item")
            with patch("visual_memory.jobs.get_encoder", side_effect=AssertionError("must not encode")):
                row, created, duration = remember(directory, image, "Lab", "red item")
            self.assertFalse(created)
            self.assertEqual(row["id"], original["id"])

    def test_scene_gate_precedes_embedding_and_notices_color_changes(self):
        gate = SceneGate(minimum_interval=2, maximum_interval=30)
        red, blue = Image.new("RGB", (32, 32), "red"), Image.new("RGB", (32, 32), "blue")
        self.assertTrue(gate.useful(red, 0))
        self.assertFalse(gate.useful(red, 3))
        self.assertTrue(gate.useful(blue, 4))
        self.assertFalse(gate.useful(blue, 5))
        self.assertTrue(gate.useful(blue, 35))
        self.assertTrue(gate.useful(blue, 35.1, force=True))

    def test_memory_schema_upgrade_and_event_link(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(directory)
            row, _ = store.add(Image.new("RGB", (10, 10)), [1, 0], "test", "Lab",
                               metadata={"simulated": True})
            store.event("obstacle_stop", {"simulated": True}, row["id"])
            self.assertTrue(json.loads(store.get(row["id"])["metadata"])["simulated"])
            self.assertEqual(store.events()[0]["observation_id"], row["id"])
            self.assertEqual(store.locations("test"), ["Lab"])

    def test_existing_eight_column_database_migrates_without_losing_memories(self):
        with tempfile.TemporaryDirectory() as directory:
            database = Path(directory) / "memory.sqlite3"
            with sqlite3.connect(database) as db:
                db.execute("CREATE TABLE observations (id TEXT PRIMARY KEY, observed_at TEXT NOT NULL, "
                    "location TEXT NOT NULL, note TEXT NOT NULL, image_path TEXT NOT NULL, "
                    "fingerprint TEXT NOT NULL, model_id TEXT NOT NULL, embedding TEXT NOT NULL)")
                db.execute("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?)", (
                    "old", "2025-01-01T00:00:00+00:00", "Lab", "old note", "images/old.jpg",
                    "[]", "test", "[1,0]"))
            store = MemoryStore(directory)
            self.assertEqual(store.get("old")["note"], "old note")
            self.assertEqual(json.loads(store.get("old")["metadata"]), {})
            store.add(Image.new("RGB", (10, 10)), [1, 0], "test", "Lab")
            self.assertEqual(len(store.list()), 2)

    def test_memory_queue_is_bounded_and_preserves_pending_event(self):
        with tempfile.TemporaryDirectory() as directory:
            session = RobotSession(directory, None, None, SimulatedRobot(), "Lab")
            session._enqueue((Frame(1, 0, None), [], "event"))
            for n in range(2, 20):
                session._enqueue((Frame(n, 0, None), [], None))
            self.assertEqual(session.pending.qsize(), 1)
            self.assertEqual(session.pending.get_nowait()[2], "event")

    def test_failed_worker_latches_stop(self):
        with tempfile.TemporaryDirectory() as directory:
            robot = SimulatedRobot()
            robot.arm()
            session = RobotSession(directory, None, None, robot, "Lab")
            session.fail(RuntimeError("camera failed"))
            self.assertTrue(session.halt.is_set())
            self.assertTrue(robot.estop)
            self.assertIn("camera failed", session.snapshot()["errors"])

    def test_simulation_stop_requires_separate_reset_and_arm(self):
        robot = SimulatedRobot()
        robot.arm()
        robot.stop(emergency=True)
        with self.assertRaises(RuntimeError):
            robot.arm()
        robot.reset()
        self.assertFalse(robot.armed)
        robot.arm()
        self.assertTrue(robot.armed)

    def test_workers_save_evidence_block_obstacle_and_shutdown(self):
        class Camera:
            released = False

            def isOpened(self):
                return True

            def read(self):
                time.sleep(.01)
                return True, np.zeros((32, 32, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        class Detector:
            def detect(self, image):
                return [Detection("chair", .9, (.2, .2, .8, .8))]

        class Encoder:
            model_id = "integration-test"

            def images(self, images):
                return [[1, 0] for _ in images]

        def wait_until(predicate):
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if predicate():
                    return
                time.sleep(.01)
            self.fail("Worker condition not reached")

        camera = Camera()
        cv = SimpleNamespace(VideoCapture=lambda source: camera, COLOR_BGR2RGB=1,
                             cvtColor=lambda frame, code: frame)
        with tempfile.TemporaryDirectory() as directory, patch.dict("sys.modules", {"cv2": cv}):
            robot = SimulatedRobot()
            session = RobotSession(directory, Encoder, Detector, robot, "Test lab").start()
            try:
                wait_until(lambda: session.snapshot()["saved"] > 0)
                robot.distance = .2
                robot.arm()
                session.command("forward")
                wait_until(lambda: any(json.loads(e["payload"])["reason"] == "obstacle_clearance"
                                      for e in session.store.events()))
                self.assertFalse(any(c.get("linear", 0) > 0 for c in robot.commands))
                robot.distance = 1
                session.command("forward")
                wait_until(lambda: any(c.get("linear", 0) > 0 for c in robot.commands))
            finally:
                session.close()
            self.assertTrue(camera.released)
            self.assertTrue(all(not thread.is_alive() for thread in session.threads))
            self.assertFalse(robot.armed)
            self.assertTrue(robot.estop)


class ProtocolTests(unittest.TestCase):
    def test_real_transport_rejects_missing_key_and_legacy_firmware(self):
        with self.assertRaises(ValueError):
            GuardedESP("http://192.168.4.1", "")
        robot = GuardedESP("http://192.168.4.1", "unit-test-key-not-secret")
        with patch.object(robot, "request", return_value={}):
            with self.assertRaises(RuntimeError):
                robot.reading()

    def test_range_age_accounts_for_device_staleness(self):
        robot = GuardedESP("http://192.168.4.1", "unit-test-key-not-secret")
        with patch.object(robot, "request", return_value={"protocol": "annie-guard-v1",
                "range_m": .5, "range_age_ms": 5000, "range_valid": True}):
            reading = robot.reading()
        self.assertGreaterEqual(time.monotonic() - reading.captured_at, 5)

    def test_ollama_and_openai_streams(self):
        streams = [
            ("ollama", b'{"message":{"content":"hello"}}\n{"done":true}\n'),
            ("openai", b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n'),
        ]
        for backend, raw in streams:
            with patch("visual_memory.answers.urlopen") as request:
                request.return_value.__enter__.return_value = io.BytesIO(raw)
                self.assertEqual("".join(chat([], "test", backend=backend, stream=True)), "hello")

    def test_optional_scene_model_receives_image_without_motion_authority(self):
        with patch("visual_memory.answers.chat", return_value=iter(["A possible chair."])) as request:
            result = describe_scene(Image.new("RGB", (10, 10)), "chair", "vision-test")
        self.assertEqual(result, "A possible chair.")
        messages = request.call_args.args[0]
        self.assertTrue(messages[0]["images"])
        self.assertIn("Do not issue movement", messages[0]["content"])

    def test_background_generation_exposes_tokens_and_errors(self):
        def generate(on_token):
            on_token("Hello")
            return "Hello"
        job = Generation(generate)
        job.future.result(timeout=2)
        self.assertEqual(job.snapshot(), ("Hello", None, True))


if __name__ == "__main__":
    unittest.main()
