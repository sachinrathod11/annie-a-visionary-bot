"""Simple motion and stop never depend on an LLM response or bracket formatting."""
from dataclasses import dataclass
import math
import re


@dataclass(frozen=True)
class Intent:
    kind: str
    task: str = ""
    duration: float = 1.0
    content: str = ""


NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"


def route(text, wake_phrase=None):
    raw = text.strip()
    value = re.sub(r"[^a-z0-9/ .-]", " ", raw.casefold()).strip(" .!?")
    value = re.sub(r"\s+", " ", value)
    if not value:
        return Intent("ignore")
    for prefix in ("hey annie ", "annie "):
        if value.startswith(prefix):
            value = value[len(prefix):]
            break
    value = re.sub(r"^please | please$", "", value).strip()
    # Stop is always accepted even when transcription-based wake gating is enabled.
    if value in {"stop", "stop now", "stop moving", "emergency stop", "halt", "freeze"}:
        return Intent("stop")
    if value in {"/bye", "bye", "goodbye", "quit", "exit"}:
        return Intent("bye")
    if wake_phrase and not raw.casefold().startswith(wake_phrase.casefold()):
        return Intent("ignore")
    if value in {"arm", "arm robot", "reset stop", "reset emergency stop"}:
        return Intent("reset" if value.startswith("reset") else "arm")
    if value in {"what do you see", "what can you see", "describe your surroundings", "look around"}:
        return Intent("vision")
    match = re.fullmatch(
        r"(?:move |go |turn )?(?:to the )?(forward|forwards|backward|backwards|back|left|right)"
        r"(?: (?:slowly|gently))?(?: for (\d+(?:\.\d+)?) (?:second|seconds))?", value)
    if match:
        task = {"forwards": "forward", "backwards": "backward", "back": "backward"}.get(match[1], match[1])
        duration = float(match[2] or 1)
        if not 0 < duration <= 2:
            return Intent("invalid", content="Use a duration above zero and at most two seconds.")
        return Intent("move", task, duration)
    if re.fullmatch(r"(?:draw|trace|make|move in)(?: a)? (square|triangle|zigzag)", value):
        return Intent("shape", content=value)
    return Intent("chat", content=raw)


def parse_action_blocks(text):
    """Strict signed triples; accept labeled lines with or without brackets."""
    commands = []
    for line in text.splitlines():
        # Multiple bracket blocks per line are supported, but prose is never interpreted as numbers.
        blocks = re.findall(r"\[[^\[\]]*\]", line) or [line.strip()]
        for block in blocks:
            body = block.strip().strip("[]").strip()
            pattern = rf"(?:LIN\s+)?({NUMBER})\s*(?:,\s*|\s+)(?:ANG\s+)?({NUMBER})\s*(?:,\s*|\s+)({NUMBER})"
            match = re.fullmatch(pattern, body, re.IGNORECASE)
            if not match:
                continue
            values = tuple(map(float, match.groups()))
            lin, ang, duration = values
            if all(map(math.isfinite, values)) and abs(lin) <= 1 and abs(ang) <= 1 and 0 < duration <= 5:
                commands.append(values)
    if len(commands) > 20 or sum(c[2] for c in commands) > 20:
        return []
    return commands


class SentenceBuffer:
    def __init__(self):
        self.buffer = ""

    def feed(self, chunk, final=False):
        self.buffer += chunk
        result = []
        while True:
            match = re.search(r"[.!?](?:\s+|$)", self.buffer)
            if not match:
                break
            end = match.end()
            result.append(self.buffer[:end].strip())
            self.buffer = self.buffer[end:]
        if final and self.buffer.strip():
            result.append(self.buffer.strip())
            self.buffer = ""
        return result
