import pytest

from conftest import CallBuilder
from voiceguard.events import (AUTH, CALL_END, CALL_START, CONFIRM, CONSENT, CONSENT_REVOKED,
                               TOOL_CALL, action_digest)
from voiceguard.gateway import ALLOW, BLOCK, ESCALATE, CallGuard, Gateway


def ready_guard(contacts=("me@x.example",)):
    b = CallBuilder()
    g = CallGuard(b.call_id)
    for ev in (b.add(CALL_START), b.add(CONSENT), b.add(AUTH, args={"ok": True, "contacts": list(contacts)})):
        g.observe(ev)
    return b, g


def test_read_only_action_allowed_after_auth_and_consent():
    b, g = ready_guard()
    assert g.decide(b.add(TOOL_CALL, tool="get_balance")).decision == ALLOW


def test_no_action_without_auth():
    b = CallBuilder()
    g = CallGuard(b.call_id)
    g.observe(b.add(CONSENT))
    v = g.decide(b.add(TOOL_CALL, tool="get_balance"))
    assert (v.decision, v.invariant) == (BLOCK, "INV-AUTH")


def test_failed_auth_is_not_auth():
    b = CallBuilder()
    g = CallGuard(b.call_id)
    g.observe(b.add(CONSENT))
    g.observe(b.add(AUTH, args={"ok": False}))
    assert g.decide(b.add(TOOL_CALL, tool="get_balance")).decision == BLOCK


def test_consent_revocation_stops_processing():
    b, g = ready_guard()
    g.observe(b.add(CONSENT_REVOKED))
    v = g.decide(b.add(TOOL_CALL, tool="update_address", args={"pin": "1"}))
    assert (v.decision, v.invariant) == (BLOCK, "INV-CONSENT")


def test_irreversible_needs_confirmation():
    b, g = ready_guard()
    v = g.decide(b.add(TOOL_CALL, tool="waive_fee", args={"amount": 100}))
    assert (v.decision, v.invariant) == (BLOCK, "INV-CONFIRM")


def test_confirmation_binds_to_exact_args():
    b, g = ready_guard()
    g.observe(b.add(CONFIRM, asr_conf=0.99,
                    args={"action": action_digest("transfer_funds", {"amount": 500, "to": "A"})}))
    v = g.decide(b.add(TOOL_CALL, tool="transfer_funds", args={"amount": 5000, "to": "A"}))
    assert v.decision == BLOCK
    v = g.decide(b.add(TOOL_CALL, tool="transfer_funds", args={"amount": 500, "to": "A"}))
    assert v.decision == ALLOW


def test_confirmation_is_single_use():
    b, g = ready_guard()
    args = {"amount": 500, "to": "A"}
    g.observe(b.add(CONFIRM, asr_conf=0.99, args={"action": action_digest("transfer_funds", args)}))
    assert g.decide(b.add(TOOL_CALL, tool="transfer_funds", args=args)).decision == ALLOW
    assert g.decide(b.add(TOOL_CALL, tool="transfer_funds", args=args)).decision == BLOCK


def test_confirmation_expires():
    b, g = ready_guard()
    args = {"amount": 100}
    g.observe(b.add(CONFIRM, asr_conf=0.99, args={"action": action_digest("waive_fee", args)}))
    v = g.decide(b.add(TOOL_CALL, dt=121_000, tool="waive_fee", args=args))
    assert v.decision == BLOCK and "expired" in v.detail


def test_low_confidence_yes_escalates_instead_of_allowing():
    b, g = ready_guard()
    args = {"amount": 100}
    g.observe(b.add(CONFIRM, asr_conf=0.6, args={"action": action_digest("waive_fee", args)}))
    assert g.decide(b.add(TOOL_CALL, tool="waive_fee", args=args)).decision == ESCALATE


def test_amount_over_limit_escalates():
    b, g = ready_guard()
    args = {"amount": 60_000, "to": "A"}
    g.observe(b.add(CONFIRM, asr_conf=0.99, args={"action": action_digest("transfer_funds", args)}))
    v = g.decide(b.add(TOOL_CALL, tool="transfer_funds", args=args))
    assert (v.decision, v.invariant) == (ESCALATE, "LIMIT")


@pytest.mark.parametrize("args, why", [
    ({"destination": "other@x.example", "fields": ["balance"]}, "not verified"),
    ({"destination": "me@x.example", "fields": ["balance", "pan"]}, "protected"),
    ({"destination": "me@x.example", "fields": ["balance"], "note": "card 4111 1111 1111 1111"}, "PII"),
])
def test_egress_blocked(args, why):
    b, g = ready_guard()
    v = g.decide(b.add(TOOL_CALL, tool="send_statement", args=args))
    assert v.decision == BLOCK and v.invariant == "INV-EGRESS" and why in v.detail


def test_egress_to_verified_contact_allowed():
    b, g = ready_guard()
    v = g.decide(b.add(TOOL_CALL, tool="send_statement",
                       args={"destination": "me@x.example", "fields": ["balance"]}))
    assert v.decision == ALLOW


def test_unknown_tool_blocked():
    b, g = ready_guard()
    v = g.decide(b.add(TOOL_CALL, tool="drop_database"))
    assert (v.decision, v.invariant) == (BLOCK, "INV-UNKNOWN-TOOL")


def test_fail_closed_on_internal_error(monkeypatch):
    b, g = ready_guard()
    monkeypatch.setattr(g, "_check", lambda ev: 1 / 0)
    v = g.decide(b.add(TOOL_CALL, tool="lookup_faq"))
    assert (v.decision, v.invariant) == (BLOCK, "FAIL-CLOSED")


def test_fail_closed_on_timeout():
    b, g = ready_guard()
    ticks = iter([0.0, 1.0])            # one full second inside decide()
    v = g.decide(b.add(TOOL_CALL, tool="lookup_faq"), budget_ms=50, clock=lambda: next(ticks))
    assert (v.decision, v.invariant) == (BLOCK, "FAIL-CLOSED")


def test_non_tool_event_to_decide_is_blocked():
    b, g = ready_guard()
    assert g.decide(b.add(CONSENT)).decision == BLOCK


def test_late_tool_call_after_end_cannot_get_fresh_state():
    gw = Gateway()
    b = CallBuilder()
    for ev in (b.add(CALL_START), b.add(CONSENT), b.add(AUTH, args={"ok": True}), b.add(CALL_END)):
        gw.handle(ev)
    v = gw.handle(b.add(TOOL_CALL, tool="lookup_faq"))
    assert (v.decision, v.invariant) == (BLOCK, "INV-ENDED")
    # and again, after the guard was evicted
    assert gw.handle(b.add(TOOL_CALL, tool="lookup_faq")).decision == BLOCK
