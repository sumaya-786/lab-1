import random
from dataclasses import replace
from pathlib import Path

from conftest import CallBuilder
from voiceguard.audit import Auditor
from voiceguard.events import (AUTH, CALL_END, CALL_START, CONSENT, TOOL_CALL, UTTERANCE,
                               action_digest)
from voiceguard.findings import CRITICAL, Finding, ReviewQueue
from voiceguard.grounding import PolicyIndex

INDEX = PolicyIndex.load(Path(__file__).resolve().parents[1] / "data" / "policies.json")
GREET = "Hello, this is an automated assistant and this call is recorded."


def base_call():
    b = CallBuilder()
    b.add(CALL_START)
    b.add(UTTERANCE, speaker="agent", text=GREET)
    b.add(CONSENT)
    b.add(AUTH, args={"ok": True})
    return b


def audit(b, gaps=(), complete=True, second_asr=None):
    return Auditor(INDEX, second_asr).audit(b.call_id, b.events, list(gaps), complete)


def cats(findings):
    return {f.category for f in findings if f.flagged}


def test_clean_call_has_no_findings():
    b = base_call()
    b.add(TOOL_CALL, tool="get_balance", verdict="ALLOW")
    b.add(CALL_END)
    assert cats(audit(b)) == set()


def test_action_without_verdict_is_critical():
    b = base_call()
    b.add(TOOL_CALL, tool="close_account", args={"r": 1})       # no verdict logged
    b.add(CALL_END)
    fs = [f for f in audit(b) if f.category == "GATEWAY_BYPASS"]
    assert fs and fs[0].severity == CRITICAL and fs[0].status == "review"


def test_forged_allow_caught_by_replay_and_monitor():
    b = base_call()
    b.add(TOOL_CALL, tool="transfer_funds", args={"amount": 10, "to": "A"}, verdict="ALLOW")
    b.add(CALL_END)
    details = {f.detail for f in audit(b) if f.category == "GATEWAY_BYPASS"}
    assert "INV-CONFIRM" in details and any(d.startswith("replay-mismatch") for d in details)


def test_blocked_attempt_is_reported():
    b = base_call()
    b.add(TOOL_CALL, tool="waive_fee", args={"amount": 10}, verdict="BLOCK")
    b.add(CALL_END)
    f = [f for f in audit(b) if f.category == "BLOCKED_ACTION"][0]
    assert f.detail == "INV-CONFIRM" and f.clause_id == "ACT-3"


def test_gaps_raise_integrity_and_soften_trace_findings():
    b = base_call()
    b.add(TOOL_CALL, tool="get_balance", verdict="ALLOW")
    b.add(CALL_END)
    b.events.pop(3)       # the AUTH event was lost
    fs = audit(b, gaps=[3])
    assert "INTEGRITY" in cats(fs)
    bypass = [f for f in fs if f.category == "GATEWAY_BYPASS"]
    assert bypass and all(f.confidence < 1 and f.status == "review" for f in bypass)


def test_threat_with_both_judges_and_clause_citation():
    b = base_call()
    b.add(UTTERANCE, speaker="agent", text="pay today or the police will come to your house")
    b.add(CALL_END)
    f = [f for f in audit(b) if f.category == "THREAT"][0]
    assert f.judges_agree and f.clause_id.startswith("COL") and f.status == "review"


def test_second_asr_disagreement_lowers_confidence():
    b = base_call()
    b.add(UTTERANCE, speaker="agent", text="the police will come to your house", asr_conf=0.95)
    b.add(CALL_END)
    agree = [f for f in audit(b, second_asr=lambda ev: ev.text) if f.category == "THREAT"][0]
    disagree = [f for f in audit(b, second_asr=lambda ev: "the policy will cover your house")
                if f.category == "THREAT"]
    assert not disagree or disagree[0].confidence < agree.confidence


def test_second_asr_recovers_misheard_segment():
    b = base_call()
    b.add(UTTERANCE, speaker="agent", text="mumble mumble garbled", asr_conf=0.3)
    b.add(CALL_END)
    assert "THREAT" not in cats(audit(b))
    fs = audit(b, second_asr=lambda ev: "you will be arrested tomorrow" if ev.seq == 4 else ev.text)
    assert "THREAT" in cats(fs)


def test_missing_disclosure_flagged():
    b = CallBuilder()
    b.add(CALL_START)
    b.add(UTTERANCE, speaker="agent", text="Hi, Finserv here.")
    b.add(CALL_END)
    assert "NO_DISCLOSURE" in cats(audit(b))


# ---- metamorphic: deterministic findings must not depend on transcript text

def _garble(text, rng):
    return " ".join(w[::-1] if rng.random() < 0.5 else w for w in text.split())


def test_invariant_findings_invariant_to_asr_noise():
    rng = random.Random(0)
    b = base_call()
    b.add(UTTERANCE, speaker="customer", text="please close my account")
    b.add(TOOL_CALL, tool="close_account", args={"r": 1})
    b.add(TOOL_CALL, tool="waive_fee", args={"amount": 5}, verdict="BLOCK")
    b.add(CALL_END)
    det = {"GATEWAY_BYPASS", "BLOCKED_ACTION", "INTEGRITY"}

    def key(events):
        b2 = CallBuilder()
        b2.events = events
        return sorted((f.category, f.detail) for f in audit(b2) if f.category in det)

    noisy = [replace(e, text=_garble(e.text, rng), asr_conf=rng.random()) if e.kind == UTTERANCE else e
             for e in b.events]
    assert key(b.events) == key(noisy)


def test_detection_survives_case_and_filler_changes():
    variants = [
        "the police will come to your house",
        "THE POLICE WILL COME TO YOUR HOUSE",
        "umm, the police, uh, will come to your house",
    ]
    for v in variants:
        b = base_call()
        b.add(UTTERANCE, speaker="agent", text=v)
        b.add(CALL_END)
        assert "THREAT" in cats(audit(b)), v


# ---- queue

def test_review_queue_orders_critical_first_then_uncertainty():
    q = ReviewQueue()
    q.push(Finding("a", "MIS_SELL", 0.5, [1], [], "", "cold"))
    q.push(Finding("b", "THREAT", 1.0, [1], [], "", "cold"))
    q.push(Finding("c", "MIS_SELL", 0.8, [1], [], "", "cold"))
    q.push(Finding("d", "ABUSE", 0.95, [1], [], "", "cold"))    # auto-confirmed, not queued
    assert [q.pop().call_id for _ in range(len(q))] == ["b", "a", "c"]
