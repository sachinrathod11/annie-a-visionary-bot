"""Rule-first voice/text entry point. Simulation is the default."""
import argparse
import os
import time
from threading import Event, Thread
from voice.commands import parse_action_blocks as process_action_blocks, SentenceBuffer


def process_text_in_chunks(text, chunk_size=2):
    sentences = SentenceBuffer().feed(text, final=True)
    return [" ".join(sentences[i:i+chunk_size]) for i in range(0, len(sentences), chunk_size)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="store_true", help="Typed input instead of microphone")
    parser.add_argument("--speak", action="store_true", help="Optional Piper speech output")
    parser.add_argument("--camera", help="Attach live vision: camera index, video or stream URL")
    parser.add_argument("--real", action="store_true", help="Guarded ESP, disarmed until explicit 'arm'")
    parser.add_argument("--host", default="http://192.168.4.1")
    parser.add_argument("--location", default="Study area")
    parser.add_argument("--wake-phrase", help="Transcription activation phrase, e.g. 'hey annie'")
    args = parser.parse_args()
    if args.real and args.camera is None:
        parser.error("Real control requires a camera and guarded range firmware.")
    from voice.agent import VoiceAgent
    from voice.audio import MicrophoneListener, SpeechWorker
    session, listener = None, None
    heartbeat = Event()
    if args.camera is not None:
        from robotics.runtime import RobotSession
        from robotics.transport import SimulatedRobot, GuardedESP
        from robotics.perception import YoloDetector
        from visual_memory.jobs import get_encoder
        from visual_memory.config import MEMORY_DIR
        robot = GuardedESP(args.host, os.getenv("ANNIE_ROBOT_KEY", "")) if args.real else SimulatedRobot()
        source = int(args.camera) if args.camera.isdecimal() else args.camera
        session = RobotSession(MEMORY_DIR, get_encoder, YoloDetector, robot, args.location, source).start()
        def touch():
            while not heartbeat.wait(.1):
                session.touch()
        Thread(target=touch, daemon=True).start()
    agent = VoiceAgent(session, model=os.getenv("ANNIE_VOICE_MODEL", "bot_annie"),
                       speech=SpeechWorker() if args.speak else None, wake_phrase=args.wake_phrase)
    print("REAL, DISARMED" if args.real else "SIMULATION — no physical movement")
    print("Commands: forward/backward, turn left/right, stop, reset stop, arm, what do you see?, /bye")
    print("Voice stop includes recognition latency; keep the physical power stop accessible.")
    try:
        if not args.text:
            listener = MicrophoneListener(agent).start()
            print("Capture started; the local recognizer may need to download/warm up.")
        while not agent.closed:
            if args.text:
                response = agent.submit(input("You: "))
                if response == "Generating…":
                    print(response)
            else:
                if listener.status.startswith("speech unavailable"):
                    print(listener.status)
                    break
                time.sleep(.1)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        heartbeat.set()
        if listener:
            listener.close()
        agent.close()
        if session:
            session.close()


if __name__ == "__main__":
    main()
