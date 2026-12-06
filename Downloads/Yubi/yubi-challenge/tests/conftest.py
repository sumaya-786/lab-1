import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voiceguard.events import Event  # noqa: E402


class CallBuilder:
    """Small helper to write call traces in tests without counting seq by hand."""

    def __init__(self, call_id: str = "T1"):
        self.call_id = call_id
        self.events: list[Event] = []
        self.t = 1_000

    def add(self, kind: str, dt: int = 1000, **kw) -> Event:
        self.t += dt
        ev = Event(self.call_id, len(self.events), self.t, kind, **kw)
        self.events.append(ev)
        return ev
