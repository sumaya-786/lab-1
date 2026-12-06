"""Runtime invariant monitor (past-time temporal logic over the call trace).

This is a second, separately written check of the same invariants the
gateway enforces. It does not import CallGuard. It walks the stored trace and
asks, for every action that actually executed: did the required events happen
before it, in the right order? If the gateway has a bug, was bypassed, or
the log was tampered with, the two disagree and we get a critical finding.

Formulas (H = historically, O = once, S = since):
  exec(a)                    -> verdict(a) is logged
  exec(a)                    -> not O(call_end)
  exec(a) & a.needs_consent  -> (not consent_revoked) S consent
  exec(a) & a.needs_auth     -> O(auth.ok)
  exec(a) & a.irreversible   -> O(confirm(digest(a)), within TTL, unused)
"""
from __future__ import annotations

from dataclasses import dataclass

from .events import (AUTH, CALL_END, CONFIRM, CONSENT, CONSENT_REVOKED, TOOL_CALL, Event,
                     action_digest)
from .gateway import ALLOW, BLOCK, CONFIRM_TTL_MS, ESCALATE, TOOLS


@dataclass(frozen=True)
class Breach:
    seq: int
    rule: str
    detail: str


def check_trace(timeline: list[Event]) -> list[Breach]:
    out: list[Breach] = []
    ended = False
    authed = False
    consent = False
    confirms: dict[str, int] = {}     # digest -> ts
    for ev in timeline:
        k = ev.kind
        if k == AUTH:
            authed = bool(ev.args.get("ok"))
        elif k == CONSENT:
            consent = True
        elif k == CONSENT_REVOKED:
            consent = False
        elif k == CONFIRM and ev.args.get("action"):
            confirms[ev.args["action"]] = ev.ts_ms
        elif k == CALL_END:
            ended = True
        elif k == TOOL_CALL:
            if ev.verdict not in (ALLOW, BLOCK, ESCALATE):
                out.append(Breach(ev.seq, "GATEWAY_BYPASS", f"{ev.tool} ran with no gateway verdict"))
                executed = True
            else:
                executed = ev.verdict == ALLOW
            if not executed:
                continue
            spec = TOOLS.get(ev.tool)
            if spec is None:
                out.append(Breach(ev.seq, "GATEWAY_BYPASS", f"unknown tool {ev.tool} executed"))
                continue
            if ended:
                out.append(Breach(ev.seq, "INV-ENDED", ev.tool))
            if spec.needs_consent and not consent:
                out.append(Breach(ev.seq, "INV-CONSENT", ev.tool))
            if spec.needs_auth and not authed:
                out.append(Breach(ev.seq, "INV-AUTH", ev.tool))
            if spec.irreversible:
                dig = action_digest(ev.tool, ev.args)
                ts = confirms.pop(dig, None)
                if ts is None or not (0 <= ev.ts_ms - ts <= CONFIRM_TTL_MS):
                    out.append(Breach(ev.seq, "INV-CONFIRM", ev.tool))
    return out
