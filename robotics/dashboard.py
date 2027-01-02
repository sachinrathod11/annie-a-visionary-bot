"""Live camera, controller telemetry and optional snapshot descriptions."""
from functools import lru_cache
import os
from pathlib import Path

from PIL import ImageDraw
import streamlit as st

from visual_memory.answers import describe_scene
from visual_memory.config import SCENE_MODEL, LLM_BACKEND
from visual_memory.jobs import Generation, get_encoder
from .perception import YoloDetector
from .runtime import RobotSession
from .transport import GuardedESP, SimulatedRobot


@lru_cache(maxsize=1)
def detector(device):
    return YoloDetector(device)


@st.fragment(run_every=.5)
def live_status():
    session = st.session_state.get("robot_session")
    if session is None:
        return
    session.touch()
    state = session.snapshot()
    st.write("**SIMULATION — no motor hardware**" if state["simulated"] else "**REAL ROBOT**")
    if state["image"] is not None:
        image = state["image"].copy()
        draw = ImageDraw.Draw(image)
        for item in state["detections"]:
            w, h = image.size
            box = [int(v * (w if i % 2 == 0 else h)) for i, v in enumerate(item.box)]
            draw.rectangle(box, outline="lime", width=2)
            draw.text((box[0], box[1]), f"{item.label} {item.confidence:.2f}", fill="lime")
        st.image(image, caption="Latest processed camera frame; boxes are detector estimates.")
    st.write(state.get("summary", "Preparing detector and camera…"))
    columns = st.columns(3)
    columns[0].metric("Controller", state["reason"])
    distance = state.get("range_m")
    columns[1].metric("Range (unassociated)", f"{distance:.2f} m" if distance is not None else "Unavailable")
    columns[2].metric("Saved frames", state["saved"])
    st.caption(f"Detector: {state.get('detector_ms', 0):.0f} ms · "
               f"Memory: {state.get('memory_ms', 0):.0f} ms · "
               f"Static frames skipped: {state['skipped_static']} · Status: {state['status']}")
    if state["errors"]:
        st.error(" / ".join(state["errors"]))
    if state.get("memory_error"):
        st.warning("Memory recording is unavailable; perception/control remain active. " + state["memory_error"])
    if state.get("memory_fallback"):
        st.warning("Memory encoder is using CPU after a GPU failure: " + state["memory_fallback"])
    if state.get("stop_error"):
        st.warning("Robot connection/stop error: " + state["stop_error"])


@st.fragment(run_every=.5)
def scene_status():
    task = st.session_state.get("scene_generation")
    if task:
        text, error, done = task.snapshot()
        st.write(text or "Scene model is preparing an explanation…")
        if error:
            st.error(error)


def render_live(directory):
    st.subheader("Live perception & robot control")
    st.caption("Object recognition runs independently of memory and language generation. "
               "A detector cannot establish physical clearance.")
    session = st.session_state.get("robot_session")
    with st.form("start_robot"):
        mode = st.selectbox("Robot connection", ["Simulation", "Guarded ESP8266"])
        camera = st.text_input("Camera index, video path or stream URL", value="0")
        location = st.text_input("Robot location label", value="Study area")
        device = st.selectbox("Detector device", ["auto", "cuda", "cpu"])
        st.caption("CLIP uses ANNIE_DEVICE=auto/cuda/cpu; auto selects CUDA when available.")
        clearance = st.slider("Minimum obstacle clearance (meters)", .2, 1.5, .45, .05)
        host = st.text_input("Guarded ESP address", value="http://192.168.4.1")
        st.caption("Real hardware key comes from ANNIE_ROBOT_KEY, never from a committed file. "
                   "Do not operate the legacy voice controller at the same time.")
        start = st.form_submit_button("Start live session")
    if start:
        try:
            if session is not None:
                session.close()
            robot = SimulatedRobot() if mode == "Simulation" else GuardedESP(host, os.getenv("ANNIE_ROBOT_KEY", ""))
            source = int(camera) if camera.isdecimal() else camera
            session = RobotSession(directory, get_encoder, lambda: detector(device), robot,
                                   location, source, clearance).start()
            st.session_state.robot_session = session
        except Exception as error:
            st.error(str(error))
    if session is not None:
        if str(session.store.root) != str(Path(directory).resolve()):
            session.close()
            st.session_state.pop("robot_session", None)
            st.warning("Memory folder changed; restart the live session.")
            return
        left, middle, right, reset = st.columns(4)
        if left.button("Arm controlled motion", disabled=session.halt.is_set()):
            try:
                session.robot.arm()
            except Exception as error:
                st.error(str(error))
        if middle.button("STOP / latch emergency", type="primary"):
            session.stop_motion()
        if right.button("End live session"):
            session.close()
        if reset.button("Reset stop latch"):
            try:
                session.robot.reset()
            except Exception as error:
                st.error(str(error))
        if session.robot.simulated:
            session.robot.distance = st.slider("SIMULATED obstacle distance (meters)", .1, 3.0, 1.0, .05)
            st.caption("This distance is synthetic. No physical sensor is connected in simulation mode.")
        with st.form("motion_request"):
            target = st.text_input("Target detector class", value="chair")
            face = st.form_submit_button("Face visible target (max 5 seconds)")
            forward = st.form_submit_button("Forward burst (max 2 seconds)")
        if face or forward:
            try:
                session.command("face" if face else "forward", target)
            except Exception as error:
                st.error(str(error))
        live_status()
        from voice.dashboard import render_voice
        render_voice(session)
        st.caption("Forward-only range coverage blocks turning. Missing/stale range or perception blocks motion. "
                   "Snapshot descriptions never authorize a motor command.")
        with st.expander("Optional vision-language explanation (extra VRAM and latency)"):
            model = st.text_input("Snapshot vision model", value=SCENE_MODEL)
            backend = st.selectbox("Snapshot inference backend", ["ollama", "openai"],
                                   index=0 if LLM_BACKEND == "ollama" else 1)
            current = st.session_state.get("scene_generation")
            pending = current is not None and not current.snapshot()[2]
            if st.button("Explain latest snapshot", disabled=pending):
                state = session.snapshot()
                if state["image"] is None:
                    st.warning("Wait for a camera frame first.")
                else:
                    st.session_state.scene_generation = Generation(describe_scene, state["image"],
                        state.get("summary", ""), model=model, backend=backend)
            scene_status()
    st.markdown("**Recent robot events**")
    from visual_memory.store import MemoryStore
    for event in MemoryStore(directory).events(limit=8):
        with st.expander(f"{event['observed_at']} · {event['event_type']}"):
            st.json(event)
