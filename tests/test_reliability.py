"""Regressions from the user's audit; no physical movement or acoustic accuracy claims."""
import json
import os
from pathlib import Path
import tempfile
from threading import Event, RLock, Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from robotics.frames import Frame
from robotics.runtime import RobotSession
from robotics.transport import SimulatedRobot
from visual_memory.encoder import ClipEncoder
from visual_memory.retrieval import search
from visual_memory.store import MemoryStore
from voice.agent import VoiceAgent
from voice.audio import Segmenter
from voice.commands import parse_action_blocks, route, SentenceBuffer


class VoiceRegressionTests(unittest.TestCase):
    def test_simple_commands_do_not_need_model_brackets(self):
        for phrase in ("Turn right", "Annie, turn right.", "please turn right"):
            self.assertEqual(route(phrase).task, "right")
            agent = VoiceAgent(output=lambda text: None)
            try:
                with patch("voice.agent.chat", side_effect=AssertionError("must not call LLM")):
                    agent.submit(phrase)
                    deadline = time.monotonic() + .5
                    while not agent.motion.robot.commands and time.monotonic() < deadline:
                        time.sleep(.005)
                self.assertTrue(any(c.get("angular", 0) < 0 for c in agent.motion.robot.commands))
            finally:
                agent.close()
        self.assertEqual(route("turn left").task, "left")
        self.assertEqual(route("go backwards").task, "backward")

    def test_stop_preempts_chat_and_motion(self):
        started, release = Event(), Event()
        def blocked(*args, **kwargs):
            started.set()
            release.wait(2)
            yield "Do not say this after stop."
        output = []
        agent = VoiceAgent(output=output.append)
        try:
            with patch("voice.agent.chat", blocked):
                agent.submit("tell me something")
                self.assertTrue(started.wait(1))
                agent.submit("forward for 2 seconds")
                start = time.monotonic()
                self.assertEqual(agent.submit("Stop"), "Stopped.")
                self.assertLess(time.monotonic()-start, .15)
                self.assertTrue(agent.motion.robot.estop)
                release.set()
                agent.pending.result(timeout=2)
            self.assertNotIn("Do not say this after stop.", output)
        finally:
            release.set()
            agent.close()

    def test_missing_ollama_does_not_disable_commands(self):
        output, agent = [], VoiceAgent(output=lambda text: None)
        agent.output = output.append
        try:
            with patch("voice.agent.chat", side_effect=ConnectionError("server unavailable")):
                agent.submit("hello")
                agent.pending.result(timeout=2)
            self.assertIn("Response unavailable", output[-1])
            self.assertIn("Requested right", agent.submit("turn right"))
        finally:
            agent.close()

    def test_history_is_supplied_on_next_turn(self):
        calls = []
        def reply(messages, *args, **kwargs):
            calls.append(messages)
            yield "Understood."
        agent = VoiceAgent(output=lambda text: None)
        try:
            with patch("voice.agent.chat", reply):
                agent.submit("my name is Pat")
                agent.pending.result(timeout=2)
                agent.submit("what is my name")
                agent.pending.result(timeout=2)
            self.assertTrue(any(m["content"] == "my name is Pat" for m in calls[-1]))
        finally:
            agent.close()

    def test_stop_bye_wake_gate_and_strict_signed_parser(self):
        self.assertEqual(route("/bye").kind, "bye")
        self.assertEqual(route("stop", wake_phrase="hey annie").kind, "stop")
        self.assertEqual(route("forward", wake_phrase="hey annie").kind, "ignore")
        self.assertEqual(route("How do I stop a motor?").kind, "chat")
        self.assertEqual(route("forward for 0 seconds").kind, "invalid")
        self.assertEqual(parse_action_blocks("[0,-1,1]"), [(0., -1., 1.)])
        self.assertEqual(parse_action_blocks("LIN 0 ANG -1 1"), [(0., -1., 1.)])
        self.assertEqual(parse_action_blocks("I saw 3 people at 4 today 5"), [])

    def test_sentence_stream_and_pause_based_capture(self):
        buffer = SentenceBuffer()
        self.assertEqual(buffer.feed("Hello"), [])
        self.assertEqual(buffer.feed(". Next"), ["Hello."])
        self.assertEqual(buffer.feed("", final=True), ["Next"])
        segmenter = Segmenter()
        result = None
        for _ in range(8):
            self.assertIsNone(segmenter.feed(np.ones(640, dtype=np.int16)*2000))
        for _ in range(15):
            value = segmenter.feed(np.zeros(640, dtype=np.int16))
            if value is not None:
                result = value
        self.assertIsNotNone(result)
        self.assertLess(len(result)/16000, 2)  # Ends well before the old fixed 5 seconds.

    def test_voice_reads_current_vision_session(self):
        from robotics.perception import Detection
        state = {"frame_at": time.monotonic(), "detections": [Detection("chair", .9, (.2, .2, .8, .8))], "simulated": True}
        session = SimpleNamespace(robot=SimulatedRobot(), snapshot=lambda: state, stop_motion=lambda: None)
        agent = VoiceAgent(session, output=lambda text: None)
        try:
            self.assertIn("chair", agent.submit("Annie, what do you see?"))
        finally:
            agent.close()


class Tensor:
    def __init__(self, data, dtype="float32", device="cpu"):
        self.data, self.dtype, self.device = np.asarray(data), dtype, device

    def to(self, device=None, dtype=None):
        return Tensor(self.data, dtype or self.dtype, device or self.device)

    def float(self):
        return self.to(dtype="float32")

    def cpu(self):
        return self.to(device="cpu")

    def numpy(self):
        return self.data

    def __getitem__(self, key):
        return Tensor(self.data[key], self.dtype, self.device)


class GPUMemoryTests(unittest.TestCase):
    def encoder(self, fail=False):
        class Context:
            def __enter__(self): pass
            def __exit__(self, *args): pass
        class Model:
            def __init__(self, dtype): self.dtype = dtype
            def parameters(self): return iter([SimpleNamespace(dtype=self.dtype)])
            def eval(self): return self
            def encode_image(self, batch):
                if fail and batch.device == "cuda":
                    raise RuntimeError("CUDA out of memory")
                if batch.dtype != self.dtype:
                    raise RuntimeError("Input type and weight type must be the same type")
                return Tensor(np.ones((len(batch.data), 3)), self.dtype, batch.device)
            def encode_text(self, tokens):
                if tokens.dtype != "int64": raise AssertionError("Token IDs must stay integer")
                return Tensor([[1, 0, 0]])
        encoder = ClipEncoder.__new__(ClipEncoder)
        encoder.device, encoder.lock, encoder.fallback_reason = "cuda", RLock(), None
        encoder.torch = SimpleNamespace(inference_mode=Context,
            stack=lambda values: Tensor(np.stack([value.data for value in values])),
            cuda=SimpleNamespace(empty_cache=lambda: None))
        encoder.model = Model("float16")
        encoder.preprocess = lambda image: Tensor(np.zeros((3, 4, 4)))
        encoder.tokenize = lambda texts: Tensor([[1, 2]], "int64")
        encoder._create = lambda device: (Model("float32"), None, encoder.preprocess)
        return encoder

    def test_cuda_image_inputs_match_half_weights_but_tokens_stay_integer(self):
        encoder = self.encoder()
        self.assertEqual(encoder.images([Image.new("RGB", (4, 4))]).shape, (1, 3))
        self.assertEqual(encoder.text("chair").shape, (3,))
        self.assertEqual(encoder.device, "cuda")

    def test_cuda_oom_retries_on_cpu(self):
        encoder = self.encoder(fail=True)
        with self.assertWarns(RuntimeWarning):
            output = encoder.image(Image.new("RGB", (4, 4)))
        self.assertEqual(output.shape, (3,))
        self.assertEqual(encoder.device, "cpu")
        self.assertIn("out of memory", encoder.fallback_reason)

    def test_memory_failure_does_not_halt_live_control(self):
        class Broken:
            def images(self, images): raise RuntimeError("memory-only failure")
        with tempfile.TemporaryDirectory() as directory:
            session = RobotSession(directory, Broken, None, SimulatedRobot(), "Lab")
            session._enqueue((Frame(1, time.monotonic(), Image.new("RGB", (4, 4))), [], None))
            thread = Thread(target=session._remember)
            thread.start()
            thread.join(timeout=2)
            self.assertFalse(session.halt.is_set())
            self.assertIn("memory-only failure", session.snapshot()["memory_error"])

    def test_real_cuda_embeddings_opt_in(self):
        if os.getenv("ANNIE_RUN_GPU_TESTS") != "1":
            self.skipTest("Set ANNIE_RUN_GPU_TESTS=1 on the RTX laptop for real CUDA validation")
        import torch
        self.assertTrue(torch.cuda.is_available(), "CUDA was requested but is unavailable")
        encoder = ClipEncoder("cuda")
        output = encoder.images([Image.new("RGB", (224, 224))])
        text = encoder.text("a chair")
        self.assertTrue(np.isfinite(output).all())
        self.assertTrue(np.isfinite(text).all())
        self.assertEqual(encoder.device, "cuda", "Unexpected CPU fallback during real GPU validation")
        self.assertEqual(output.shape[1], len(text))


class HybridSearchAndCleanupTests(unittest.TestCase):
    def test_notes_and_labels_can_match_below_image_threshold(self):
        encoder = SimpleNamespace(model_id="test", text=lambda text: [1, 0])
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(directory)
            row, _ = store.add(Image.new("RGB", (4, 4)), [0, 1], "test", "Lab", "red bottle")
            result = search(store, encoder, "Have you ever seen a red bottle?", min_similarity=.9)
            self.assertEqual(result[0]["id"], row["id"])
            self.assertEqual(result[0]["match_sources"], ["notes"])
            store.add(Image.new("RGB", (4, 4)), [0, 1], "test", "Lab", "",
                      metadata={"detections": [{"label": "chair"}]})
            self.assertIn("detector_labels", search(store, encoder, "chair", min_similarity=.9)[0]["match_sources"])
            self.assertEqual(search(store, encoder, "green bottle", min_similarity=.9), [])
            suggestions = search(store, encoder, "green bottle", min_similarity=.9, include_candidates=True)
            self.assertTrue(all(not r["qualified"] for r in suggestions))

    def test_delete_cascades_crops_and_ratings_but_preserves_events(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(directory)
            row, _ = store.add(Image.new("RGB", (4, 4)), [1, 0], "test", "Lab")
            crop, _ = store.add(Image.new("RGB", (2, 2)), [1, 0], "test", "Lab", "crop",
                                metadata={"parent_id": row["id"]})
            store.rate("chair", crop["id"], [1, 0, 0], 2, "test")
            store.event("stop", {}, row["id"])
            self.assertEqual(store.delete(row["id"]), 2)
            self.assertEqual(store.list(), [])
            self.assertEqual(store.feedback("test"), [])
            self.assertIsNone(store.events()[0]["observation_id"])
            self.assertFalse(list(store.images.glob("*.jpg")))

    def test_cleanup_never_deletes_paths_outside_image_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory)/"memory")
            outside = Path(directory)/"private.txt"
            outside.write_text("keep")
            row, _ = store.add(Image.new("RGB", (4, 4)), [1, 0], "test", "Lab")
            with store.connect() as db:
                db.execute("UPDATE observations SET image_path=? WHERE id=?", (str(outside), row["id"]))
            store.delete(row["id"])
            self.assertEqual(outside.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
