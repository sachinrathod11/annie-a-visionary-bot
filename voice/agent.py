"""Listening/typed input stays independent of motion, chat and optional TTS."""
from concurrent.futures import Future
from threading import Event, Lock, Thread
import time

from robotics.control import Decision
from robotics.perception import scene_summary
from robotics.transport import SimulatedRobot
from visual_memory.answers import chat
from visual_memory.config import LLM_MODEL
from .commands import parse_action_blocks, route, SentenceBuffer


class MotionWorker:
    def __init__(self, session=None):
        self.session = session
        self.robot = session.robot if session else SimulatedRobot()
        if session is None:
            self.robot.arm()  # Explicitly simulated; real hardware is never auto-armed.
        self.lock = Lock()
        self.cancel = Event()
        self.thread = None
        self.error = None

    def stop(self):
        with self.lock:
            self.cancel.set()
            if self.session:
                self.session.stop_motion()
            else:
                self.robot.stop(emergency=True)

    def start(self, steps):
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise ValueError("A movement is running. Stop it before requesting another.")
            if not self.robot.armed or self.robot.estop:
                raise ValueError("Robot is disarmed/stopped. Reset and explicitly arm before moving.")
            self.cancel = Event()
            self.error = None
            self.thread = Thread(target=self._run, args=(steps, self.cancel), daemon=True)
            self.thread.start()

    def _run(self, steps, cancel):
        try:
            for task, duration in steps:
                if cancel.is_set():
                    return
                if self.session:
                    requested_at = time.monotonic()
                    self.session.command(task, duration=duration)
                    until = time.monotonic() + duration
                    while not cancel.wait(.03) and time.monotonic() < until:
                        if self.session.halt.is_set():
                            return
                        state = self.session.snapshot()
                        if state.get("control_at", 0) >= requested_at and state["reason"] in (
                                "obstacle_clearance", "range_unavailable", "stale_perception",
                                "turn_clearance_unavailable", "emergency_stop", "disarmed", "robot_connection_error"):
                            self.error = state["reason"]
                            self.stop()
                            return
                else:
                    linear = .15 if task == "forward" else -.15 if task == "backward" else 0
                    angular = .2 if task == "left" else -.2 if task == "right" else 0
                    until = time.monotonic() + duration
                    while not cancel.is_set() and time.monotonic() < until:
                        with self.lock:
                            if cancel.is_set():
                                return
                            self.robot.send(Decision(linear, angular, .15, "voice_" + task))
                        cancel.wait(min(.1, max(0, until-time.monotonic())))
                    with self.lock:
                        if not cancel.is_set():
                            self.robot.stop()
        except Exception as error:
            self.error = str(error)
            self.stop()

    def close(self):
        self.stop()
        if self.thread:
            self.thread.join(timeout=1)


class VoiceAgent:
    def __init__(self, session=None, model=LLM_MODEL, output=print, speech=None, wake_phrase=None):
        self.session, self.model, self.output, self.speech = session, model, output, speech
        self.wake_phrase = wake_phrase
        self.motion = MotionWorker(session)
        self.pending = None
        self.generation = 0
        self.lock = Lock()
        self.history = []
        self.closed = False

    def say(self, text):
        self.output(text)
        if self.speech:
            self.speech.submit(text)
        return text

    def emit(self, text, generation):
        with self.lock:
            if not self.closed and generation == self.generation:
                self.say(text)

    def submit(self, text):
        if self.closed:
            return ""
        intent = route(text, self.wake_phrase)
        if intent.kind in ("stop", "bye"):
            # No wait for a model, a movement timer, a TTS sentence, or the chat executor.
            with self.lock:
                self.generation += 1
            self.motion.stop()
            if self.speech:
                self.speech.cancel()
            if intent.kind == "bye":
                self.closed = True
            return self.say("Stopped." if intent.kind == "stop" else "Stopped. Goodbye.")
        if intent.kind == "ignore":
            return ""
        if intent.kind == "invalid":
            return self.say(intent.content)
        if intent.kind in ("arm", "reset"):
            try:
                getattr(self.motion.robot, intent.kind)()
                return self.say("Armed." if intent.kind == "arm" else "Stop latch reset; robot remains disarmed.")
            except Exception as error:
                return self.say(str(error))
        if intent.kind == "move":
            try:
                if self.session and not self.motion.robot.simulated and intent.task != "forward":
                    return self.say("Movement blocked: the physical firmware has forward-only clearance sensing.")
                self.motion.start([(intent.task, intent.duration)])
                return self.say(f"Requested {intent.task} for {intent.duration:g} seconds.")
            except Exception as error:
                return self.say(str(error))
        if intent.kind == "vision":
            if not self.session:
                return self.say("No live camera session is connected.")
            state = self.session.snapshot()
            if state["frame_at"] is None or time.monotonic() - state["frame_at"] > 1:
                return self.say("No fresh camera observation is available.")
            description = scene_summary(state["detections"])
            return self.say(("Simulation. " if state["simulated"] else "") + description +
                            ". Object labels are estimates; range readings are separate.")
        if self.pending and not self.pending.done():
            return self.say("An answer is already running. Stop remains available.")
        with self.lock:
            generation = self.generation
        future = Future()
        self.pending = future
        def respond():
            try:
                self._respond(intent, generation)
            finally:
                future.set_result(None)
        Thread(target=respond, daemon=True, name="annie-conversation").start()
        return "Generating…"

    def _respond(self, intent, generation):
        try:
            if intent.kind == "shape":
                prompt = "Plan a timed SIMULATED path only. Output labeled [LIN x ANG z seconds] triples; at most 20 steps/20 seconds. Positive angular means LEFT, negative RIGHT. "
                messages = [{"role": "system", "content": prompt}, {"role": "user", "content": intent.content}]
            else:
                messages = [{"role": "system", "content": "You are Annie. Reply briefly and naturally. Never output movement commands in chat."},
                            *self.history[-12:], {"role": "user", "content": intent.content}]
            content, sentences = "", SentenceBuffer()
            for piece in chat(messages, self.model, stream=True):
                with self.lock:
                    if generation != self.generation or self.closed:
                        return
                content += piece
                if intent.kind != "shape":
                    for sentence in sentences.feed(piece):
                        self.emit(sentence, generation)
            if intent.kind == "shape":
                if self.session and not self.motion.robot.simulated:
                    self.say("Model-generated shapes are available in simulation only.")
                    return
                steps = []
                for lin, ang, duration in parse_action_blocks(content):
                    if lin and ang:
                        raise ValueError("Mixed linear/angular shape commands are not supported.")
                    if duration > 2:
                        raise ValueError("Shape step duration exceeds two seconds.")
                    task = "forward" if lin > 0 else "backward" if lin < 0 else "left" if ang > 0 else "right" if ang < 0 else None
                    if task:
                        steps.append((task, duration))
                if not steps:
                    raise ValueError("The model did not return a valid shape plan; no movement started.")
                with self.lock:
                    if generation != self.generation:
                        return
                    self.motion.start(steps)
                self.say("Running a simulated shape plan; distances/angles are not calibrated.")
            else:
                for sentence in sentences.feed("", final=True):
                    self.emit(sentence, generation)
                with self.lock:
                    if generation == self.generation:
                        self.history.extend([{"role": "user", "content": intent.content},
                                             {"role": "assistant", "content": content}])
                        self.history = self.history[-12:]
        except Exception as error:
            if not self.closed and generation == self.generation:
                self.output(f"Response unavailable: {error}. Commands and stop remain available.")

    def close(self):
        self.closed = True
        self.motion.close()
        if self.speech:
            self.speech.close()
