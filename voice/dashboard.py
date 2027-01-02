"""Use the same live vision/session for typed or microphone commands."""
import queue

import streamlit as st

from .agent import VoiceAgent
from .audio import MicrophoneListener


@st.fragment(run_every=.5)
def voice_status():
    agent = st.session_state.get("live_voice_agent")
    listener = st.session_state.get("live_listener")
    if agent and agent.session.halt.is_set() and not agent.closed:
        if listener:
            listener.close()
        agent.close()
    if listener:
        st.caption("Microphone: " + listener.status)
    pending = st.session_state.get("voice_messages")
    messages = st.session_state.setdefault("voice_transcript", [])
    if pending is not None:
        while True:
            try:
                messages.append(pending.get_nowait())
            except queue.Empty:
                break
    st.session_state.voice_transcript = messages[-12:]
    for text in messages[-12:]:
        st.text(text)


def render_voice(session):
    st.markdown("**Voice / typed instructions**")
    agent = st.session_state.get("live_voice_agent")
    if agent is None or agent.session is not session:
        old_listener = st.session_state.pop("live_listener", None)
        if old_listener:
            old_listener.close()
        if agent:
            agent.close()
        messages = queue.Queue(maxsize=100)
        def output(text):
            try:
                messages.put_nowait(text)
            except queue.Full:
                pass
        agent = VoiceAgent(session, output=output)
        st.session_state.live_voice_agent = agent
        st.session_state.voice_messages = messages
        st.session_state.voice_transcript = []
    with st.form("live_voice_instruction"):
        instruction = st.text_input("Instruction", placeholder="Annie, what do you see?")
        submit = st.form_submit_button("Send instruction", disabled=session.halt.is_set())
    if submit:
        agent.submit(instruction)
    st.caption("Simple moves and stop use fixed rules. Physical turns/backward remain blocked by clearance policy.")
    listener = st.session_state.get("live_listener")
    left, right = st.columns(2)
    if left.button("Start local microphone", disabled=listener is not None or session.halt.is_set()):
        try:
            st.session_state.live_listener = MicrophoneListener(agent).start()
        except Exception as error:
            st.error("Microphone unavailable: " + str(error))
    if right.button("Stop microphone", disabled=listener is None):
        listener.close()
        st.session_state.pop("live_listener", None)
        agent.motion.stop()
    st.caption("Uses the microphone on the computer running Python. Voice stop has ASR latency; "
               "use the emergency button/power cutoff for immediate safety intervention.")
    voice_status()
