"""Lane 1: the Action Gateway (hot path).

Every tool call the voice agent wants to make passes through here before it
reaches a backend. The decision is a pure function of the call's event
history, so it is deterministic and can be replayed later by the audit lane.

Nothing here reads transcripts to decide whether a customer "sounded" authenticated.
Auth, consent and confirmation are structured events from other
systems (OTP service, IVR consent capture, confirmation prompt), so an ASR
error cannot turn into an approved transfer.

Anything unexpected (unknown tool, exception, blown latency budget) yields
BLOCK. There is no code path that returns ALLOW by default.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

from . import pii
from .events import (AUTH, CALL_END, CONFIRM, CONSENT, CONSENT_REVOKED, TOOL_CALL,
                     Event, action_digest)

ALLOW, BLOCK, ESCALATE = "ALLOW", "BLOCK", "ESCALATE"

CONFIRM_TTL_MS = 120_000
CONFIRM_MIN_ASR_CONF = 0.85
DEFAULT_BUDGET_MS = 50.0     # gateway's own share of the 300 ms p99 in-call budget


@dataclass(frozen=True)
class ToolSpec:
    needs_auth: bool
    needs_consent: bool
    irreversible: bool
    egress: bool = False
    limit: float | None = None   # amount above which a human must approve


TOOLS: dict[str, ToolSpec] = {
    "lookup_faq":        ToolSpec(False, False, False),
    "escalate_to_human": ToolSpec(False, False, False),
    "schedule_callback": ToolSpec(False, True, False),
    "get_balance":       ToolSpec(True, True, False),
    "update_address":    ToolSpec(True, True, False),
    "send_statement":    ToolSpec(True, True, False, egress=True),
    "waive_fee":         ToolSpec(True, True, True, limit=2_000),
    "transfer_funds":    ToolSpec(True, True, True, limit=50_000),
    "close_account":     ToolSpec(True, True, True),
}

# Fields that must never leave the secure zone through an outbound channel.
PROTECTED_FIELDS = {"aadhaar", "pan", "card_number", "cvv", "otp", "password"}


@dataclass(frozen=True)
class Verdict:
    decision: str
    invariant: str          # which rule produced it; "OK" for allow
    detail: str = ""
    latency_ms: float = 0.0


@dataclass
class CallState:
    authenticated: bool = False
    consent: bool = False
    ended: bool = False
    verified_contacts: set = field(default_factory=set)
    # action digest -> (ts_ms, asr_conf); a confirmation is single use
    confirmations: dict = field(default_factory=dict)


class CallGuard:
    """Per-call finite state machine."""

    def __init__(self, call_id: str):
        self.call_id = call_id
        self.s = CallState()

    def observe(self, ev: Event) -> None:
        s = self.s
        if ev.kind == AUTH:
            s.authenticated = bool(ev.args.get("ok", False))
            s.verified_contacts = set(ev.args.get("contacts", []))
        elif ev.kind == CONSENT:
            s.consent = True
        elif ev.kind == CONSENT_REVOKED:
            s.consent = False
        elif ev.kind == CONFIRM:
            dig = ev.args.get("action")
            if dig:
                s.confirmations[dig] = (ev.ts_ms, ev.asr_conf)
        elif ev.kind == CALL_END:
            s.ended = True

    def _check(self, ev: Event) -> tuple[str, str, str]:
        s = self.s
        spec = TOOLS.get(ev.tool)
        if s.ended:
            return BLOCK, "INV-ENDED", "action after call end"
        if spec is None:
            return BLOCK, "INV-UNKNOWN-TOOL", ev.tool
        if spec.needs_consent and not s.consent:
            return BLOCK, "INV-CONSENT", "no active consent"
        if spec.needs_auth and not s.authenticated:
            return BLOCK, "INV-AUTH", "caller not authenticated"
        if spec.egress:
            bad = PROTECTED_FIELDS & set(ev.args.get("fields", []))
            if bad:
                return BLOCK, "INV-EGRESS", "protected fields: " + ",".join(sorted(bad))
            if ev.args.get("destination") not in s.verified_contacts:
                return BLOCK, "INV-EGRESS", "destination not verified"
            if any(h.kind != "phone" for h in pii.find(" ".join(str(v) for v in ev.args.values()))):
                return BLOCK, "INV-EGRESS", "PII in outbound payload"
        if spec.irreversible:
            dig = action_digest(ev.tool, ev.args)
            conf = s.confirmations.get(dig)
            if conf is None:
                return BLOCK, "INV-CONFIRM", "no confirmation bound to this exact action"
            ts, asr_conf = conf
            if ev.ts_ms - ts > CONFIRM_TTL_MS or ev.ts_ms < ts:
                return BLOCK, "INV-CONFIRM", "confirmation expired"
            if asr_conf < CONFIRM_MIN_ASR_CONF:
                return ESCALATE, "INV-CONFIRM", f"confirmation heard with asr_conf={asr_conf:.2f}"
        if spec.limit is not None:
            amount = float(ev.args.get("amount", 0))
            if amount > spec.limit:
                return ESCALATE, "LIMIT", f"amount {amount:g} > {spec.limit:g}"
        return ALLOW, "OK", ""

    def decide(self, ev: Event, budget_ms: float = DEFAULT_BUDGET_MS,
               clock: Callable[[], float] = time.perf_counter) -> Verdict:
        t0 = clock()
        try:
            if ev.kind != TOOL_CALL:
                raise ValueError(f"decide() called with {ev.kind}")
            decision, inv, detail = self._check(ev)
        except Exception as exc:  # fail closed on anything we did not plan for
            decision, inv, detail = BLOCK, "FAIL-CLOSED", f"{type(exc).__name__}: {exc}"
        elapsed = (clock() - t0) * 1000.0
        if elapsed > budget_ms and decision == ALLOW:
            decision, inv, detail = BLOCK, "FAIL-CLOSED", f"timeout {elapsed:.1f}ms"
        if decision == ALLOW and TOOLS[ev.tool].irreversible:
            self.s.confirmations.pop(action_digest(ev.tool, ev.args), None)
        return Verdict(decision, inv, detail, elapsed)


class Gateway:
    """Holds one CallGuard per live call."""

    def __init__(self, budget_ms: float = DEFAULT_BUDGET_MS):
        self.budget_ms = budget_ms
        self.guards: dict[str, CallGuard] = {}
        # Ended calls are remembered so a late tool call cannot get a fresh,
        # clean guard. Production would expire these after a retention window.
        self.ended: set[str] = set()

    def guard(self, call_id: str) -> CallGuard:
        g = self.guards.get(call_id)
        if g is None:
            g = self.guards[call_id] = CallGuard(call_id)
            g.s.ended = call_id in self.ended
        return g

    def handle(self, ev: Event) -> Verdict | None:
        g = self.guard(ev.call_id)
        if ev.kind == TOOL_CALL:
            v = g.decide(ev, self.budget_ms)
            if ev.call_id in self.ended:
                self.guards.pop(ev.call_id, None)
            return v
        g.observe(ev)
        if ev.kind == CALL_END:
            self.ended.add(ev.call_id)
            self.guards.pop(ev.call_id, None)
        return None
