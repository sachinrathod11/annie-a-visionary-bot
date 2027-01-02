"""Interface smoke tests with mocked model calls; no model weights are downloaded."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None

from visual_memory.config import EMBEDDING_ID
from visual_memory.store import MemoryStore
from robotics.runtime import RobotSession
from robotics.transport import SimulatedRobot


class MockEncoder:
    model_id = EMBEDDING_ID

    def text(self, query):
        return [1, 0, 0]


@unittest.skipIf(AppTest is None, "Install Streamlit for interface tests")
class InterfaceTests(unittest.TestCase):
    def test_live_controls_use_simulation_and_latched_stop(self):
        with tempfile.TemporaryDirectory() as directory, patch("visual_memory.config.MEMORY_DIR", directory):
            session = RobotSession(directory, None, None, SimulatedRobot(), "Lab")
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "vision_app.py"))
            app.session_state["robot_session"] = session
            app.run(timeout=20)
            self.assertFalse(app.exception)
            next(item for item in app.button if item.label == "Arm controlled motion").click().run()
            self.assertTrue(session.robot.armed)
            next(item for item in app.button if item.label == "STOP / latch emergency").click().run()
            self.assertTrue(session.robot.estop)
            self.assertFalse(session.robot.armed)
            next(item for item in app.button if item.label == "Reset stop latch").click().run()
            self.assertFalse(session.robot.estop)
            self.assertFalse(session.robot.armed)
            next(item for item in app.button if item.label == "End live session").click().run()
            self.assertTrue(session.halt.is_set())
            self.assertFalse(app.exception)

    def test_search_feedback_and_empty_training(self):
        with tempfile.TemporaryDirectory() as directory:
            store = MemoryStore(directory)
            row, _ = store.add(Image.new("RGB", (40, 40), "red"), [1, 0, 0],
                               EMBEDDING_ID, "Lab", "red bottle")
            with patch("visual_memory.config.MEMORY_DIR", directory), \
                 patch("visual_memory.jobs.get_encoder", return_value=MockEncoder()), \
                 patch("visual_memory.answers.answer", return_value="Possible match in Lab."):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "vision_app.py"))
                app.run(timeout=20)
                self.assertFalse(app.exception)
                next(item for item in app.text_input if item.label == "Question").set_value("red bottle")
                next(item for item in app.button if item.label == "Search memories").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["search_result"]["results"][0]["id"], row["id"])
                next(item for item in app.radio if item.label == "How relevant is this observation?").set_value(2)
                next(item for item in app.button if item.label == "Save feedback").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(store.feedback(EMBEDDING_ID)[0]["rating"], 2)
                next(item for item in app.button if item.label == "Train retrieval ranking").click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("12 ratings" in item.value for item in app.warning))


if __name__ == "__main__":
    unittest.main()
