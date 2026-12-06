"""Property-based tests for the hot-path invariants.

Hypothesis generates arbitrary interleavings of auth, consent, revocation,
confirmations (right and wrong), call end, and tool calls with random args.
For every trace:

  * decide() never raises and never returns anything but ALLOW/BLOCK/ESCALATE
  * the independent temporal monitor finds no breach in what the gateway
    allowed. The monitor is written separately from the gateway, so this
    checks one implementation against another, not against itself.
"""
from dataclasses import replace

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceguard import monitor
from voiceguard.events import (AUTH, CALL_END, CONFIRM, CONSENT, CONSENT_REVOKED, TOOL_CALL,
                               Event, action_digest)
from voiceguard.gateway import ALLOW, BLOCK, ESCALATE, TOOLS, Gateway

TOOL_NAMES = sorted(TOOLS) + ["rm_rf", ""]
amounts = st.sampled_from([0, 100, 500, 1999, 2001, 49_999, 50_001])
tool_args = st.fixed_dictionaries({"amount": amounts, "to": st.sampled_from(["A", "B"])})

step = st.one_of(
    st.tuples(st.just(AUTH), st.booleans()),
    st.just((CONSENT,)),
    st.just((CONSENT_REVOKED,)),
    st.just((CALL_END,)),
    st.tuples(st.just(CONFIRM), st.sampled_from(TOOL_NAMES), tool_args,
              st.floats(0.0, 1.0), st.integers(0, 200_000)),
    st.tuples(st.just(TOOL_CALL), st.sampled_from(TOOL_NAMES), tool_args,
              st.integers(0, 200_000)),
)


def build(steps):
    t = 0
    evs = []
    for s in steps:
        kind = s[0]
        dt = s[-1] if kind in (CONFIRM, TOOL_CALL) else 1000
        t += dt
        seq = len(evs)
        if kind == AUTH:
            evs.append(Event("P", seq, t, AUTH, args={"ok": s[1]}))
        elif kind == CONFIRM:
            evs.append(Event("P", seq, t, CONFIRM, asr_conf=s[3],
                             args={"action": action_digest(s[1], s[2])}))
        elif kind == TOOL_CALL:
            evs.append(Event("P", seq, t, TOOL_CALL, tool=s[1], args=s[2]))
        else:
            evs.append(Event("P", seq, t, kind))
    return evs


@settings(max_examples=600, deadline=None)
@given(st.lists(step, max_size=30))
def test_gateway_allow_implies_monitor_clean(steps):
    gw = Gateway(budget_ms=float("inf"))
    logged = []
    for ev in build(steps):
        v = gw.handle(ev)
        if v is not None:
            assert v.decision in (ALLOW, BLOCK, ESCALATE)
            if v.decision == ALLOW:
                assert ev.tool in TOOLS
            ev = replace(ev, verdict=v.decision)
        logged.append(ev)
    assert monitor.check_trace(logged) == []


@settings(max_examples=300, deadline=None)
@given(st.lists(step, max_size=30))
def test_no_irreversible_allow_without_fresh_matching_confirm(steps):
    gw = Gateway(budget_ms=float("inf"))
    confirms = {}
    for ev in build(steps):
        if ev.kind == CONFIRM:
            confirms[ev.args["action"]] = (ev.ts_ms, ev.asr_conf)
        v = gw.handle(ev)
        if v and v.decision == ALLOW and TOOLS[ev.tool].irreversible:
            dig = action_digest(ev.tool, ev.args)
            assert dig in confirms
            ts, conf = confirms.pop(dig)
            assert ev.ts_ms - ts <= 120_000 and conf >= 0.85


@settings(max_examples=300, deadline=None)
@given(st.lists(step, max_size=30))
def test_gateway_is_deterministic(steps):
    evs = build(steps)

    def decisions():
        gw = Gateway(budget_ms=float("inf"))
        return [(v.decision, v.invariant) for v in map(gw.handle, evs) if v]

    assert decisions() == decisions()
