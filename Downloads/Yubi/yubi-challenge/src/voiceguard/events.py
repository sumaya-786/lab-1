"""Call event model.

Everything downstream (gateway, detectors, audit) consumes these. An event is
identified by (call_id, seq); that pair is the idempotency key at ingest.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# Event kinds emitted by the telephony layer and the agent runtime.
CALL_START = "call_start"
UTTERANCE = "utterance"
AUTH = "auth"                    # identity verified by an out-of-band check (OTP, KBA)
CONSENT = "consent"              # customer agreed to recording / processing
CONSENT_REVOKED = "consent_revoked"
CONFIRM = "confirm"              # customer confirmed a specific pending action
TOOL_CALL = "tool_call"
CALL_END = "call_end"

KINDS = {CALL_START, UTTERANCE, AUTH, CONSENT, CONSENT_REVOKED, CONFIRM, TOOL_CALL, CALL_END}


@dataclass(frozen=True)
class Event:
    call_id: str
    seq: int
    ts_ms: int
    kind: str
    speaker: str = ""                 # "agent" | "customer" for utterances
    text: str = ""                    # top ASR hypothesis
    asr_conf: float = 1.0
    nbest: tuple[str, ...] = ()       # alternative ASR hypotheses, best first
    tool: str = ""
    args: dict = field(default_factory=dict)
    verdict: str = ""                 # verdict the hot path logged for a tool_call ("" = none logged)

    def key(self) -> tuple[str, int]:
        return (self.call_id, self.seq)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["nbest"] = list(self.nbest)
        return d

    @staticmethod
    def from_dict(d: dict) -> "Event":
        d = dict(d)
        d["nbest"] = tuple(d.get("nbest", ()))
        return Event(**d)

    def canonical(self) -> bytes:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()

    def digest(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()


def action_digest(tool: str, args: dict) -> str:
    """Stable fingerprint of a tool call. A confirmation binds to this, so a
    "yes" for transferring 500 cannot be reused for transferring 50,000."""
    blob = json.dumps({"tool": tool, "args": args}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
