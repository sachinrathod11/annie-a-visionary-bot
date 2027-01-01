"""Deterministic core tests; synthetic vectors do not evaluate CLIP accuracy."""
from datetime import datetime
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from visual_memory.answers import answer
from visual_memory.encoder import load_image
from visual_memory.learning import train
from visual_memory.retrieval import search
from visual_memory.store import MemoryStore


class TestEncoder:
    model_id = "unit-test-encoder"

    def text(self, query):
        return np.array([1, 0, 0], dtype=float)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = MemoryStore(self.tmp.name)
        self.encoder = TestEncoder()

    def remember(self, vector=(1, 0, 0), location="Lab", note="", **kwargs):
        return self.store.add(Image.new("RGB", (40, 40), "red"), vector,
                              self.encoder.model_id, location, note, **kwargs)

    def test_persistence_evidence_and_timezone(self):
        row, created = self.remember(observed_at="2025-01-02T12:00:00+05:30")
        self.assertTrue(created)
        restored = MemoryStore(self.tmp.name).get(row["id"])
        self.assertEqual(restored["observed_at"], "2025-01-02T06:30:00+00:00")
        with Image.open(Path(self.tmp.name) / restored["image_path"]) as image:
            self.assertEqual(image.size, (40, 40))

    def test_near_duplicates_do_not_hide_new_place_note_or_later_visit(self):
        first, _ = self.remember(observed_at="2025-01-01T12:00:00Z")
        duplicate, created = self.remember(observed_at="2025-01-01T12:00:10Z")
        self.assertFalse(created)
        self.assertEqual(first["id"], duplicate["id"])
        for kwargs in ({"location": "Kitchen"}, {"note": "new fact"},
                       {"observed_at": "2025-01-01T12:02:00Z"}):
            options = {"observed_at": "2025-01-01T12:00:10Z", **kwargs}
            self.assertTrue(self.remember(**options)[1])

    def test_invalid_input_cannot_enter_store(self):
        for vector in ([0, 0, 0], [float("nan"), 1, 0], [[1, 0]]):
            with self.assertRaises(ValueError):
                self.remember(vector)
        with self.assertRaises(ValueError):
            self.remember(location=" ")
        with self.assertRaises(ValueError):
            self.remember(observed_at=datetime(2025, 1, 1))

    def test_retrieval_threshold_location_and_encoder_isolation(self):
        match, _ = self.remember(note="red bottle")
        self.remember((0, 1, 0), location="Kitchen")
        self.store.add(Image.new("RGB", (10, 10)), [1, 0, 0], "other-model", "Lab")
        found = search(self.store, self.encoder, "red bottle", min_similarity=.5)
        self.assertEqual([row["id"] for row in found], [match["id"]])
        self.assertEqual(search(self.store, self.encoder, "bottle", location="Kitchen"), [])

    def test_feedback_upsert_and_training_minimum(self):
        row, _ = self.remember()
        self.store.rate("Bottle?", row["id"], [1, 0, 0], 0, self.encoder.model_id)
        self.store.rate("Bottle?", row["id"], [1, 0, 0], 2, self.encoder.model_id)
        self.assertEqual(len(self.store.feedback(self.encoder.model_id)), 1)
        self.assertEqual(self.store.feedback(self.encoder.model_id)[0]["rating"], 2)
        with self.assertRaises(ValueError):
            train(self.store, self.encoder.model_id)
        with self.assertRaises(ValueError):
            self.store.rate("q", row["id"], [1, 0, 0], 3, self.encoder.model_id)

    def test_training_persists_and_evaluates_disjoint_questions(self):
        for q in range(6):
            for n in range(3):
                row, _ = self.remember(note=f"observation {q}-{n}")
                self.store.rate(f"question {q}", row["id"], [.2 + n * .1, 0, n / 2],
                                n, self.encoder.model_id)
        report = train(self.store, self.encoder.model_id)
        self.assertEqual(report["ratings"], 18)
        self.assertEqual(report["evaluation"]["heldout_ratings"], 3)
        self.assertEqual(len(report["evaluation"]["heldout_questions"]), 1)
        self.assertEqual(MemoryStore(self.tmp.name).ranker(self.encoder.model_id), report)
        self.assertTrue(np.isfinite(report["weights"]).all())
        found = search(self.store, self.encoder, "question 0")
        self.assertTrue(all(np.isfinite(row["score"]) for row in found))

    def test_answer_uses_existing_model_and_evidence(self):
        row, _ = self.remember(note="user supplied note")
        with patch("visual_memory.answers.urlopen") as request:
            request.return_value.__enter__.return_value = io.StringIO(
                json.dumps({"message": {"content": "Possible match in Lab."}})
            )
            self.assertEqual(answer("bottle?", [row], model="bot_annie"), "Possible match in Lab.")
            payload = json.loads(request.call_args.args[0].data)
            self.assertEqual(payload["model"], "bot_annie")
            self.assertIn(row["id"], payload["messages"][1]["content"])
            self.assertIn("Never emit motor commands", payload["messages"][0]["content"])
        with patch("visual_memory.answers.urlopen") as request:
            self.assertIn("couldn't find", answer("bottle?", []))
            request.assert_not_called()

    def test_load_image_bounds_dimensions(self):
        stream = io.BytesIO()
        Image.new("RGB", (3000, 2000)).save(stream, "PNG")
        stream.seek(0)
        self.assertEqual(load_image(stream).size, (1600, 1067))


if __name__ == "__main__":
    unittest.main()
