import json
import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from conftest import CallBuilder
from voiceguard.events import CALL_END, CALL_START, UTTERANCE, Event
from voiceguard.store import AuditStore, IntegrityError, reconcile, verify_log


def sample_events(n_calls=3, per_call=6):
    evs = []
    for c in range(n_calls):
        b = CallBuilder(f"C{c}")
        b.add(CALL_START)
        for i in range(per_call - 2):
            b.add(UTTERANCE, speaker="agent", text=f"turn {i}")
        b.add(CALL_END)
        evs.extend(b.events)
    return evs


@settings(max_examples=200, deadline=None)
@given(st.randoms(use_true_random=False), st.floats(0, 1))
def test_exactly_once_under_duplicates_and_reordering(rnd, dup_rate):
    evs = sample_events()
    stream = []
    for ev in evs:
        stream.append(ev)
        while rnd.random() < dup_rate * 0.9:
            stream.append(ev)
    rnd.shuffle(stream)

    s = AuditStore()
    for ev in stream:
        s.ingest(ev)
    assert s.count == len(evs)
    for c in s.calls():
        assert [e.seq for e in s.timeline(c)] == list(range(6))
        assert s.is_complete(c)


def test_conflicting_rewrite_is_rejected_and_recorded():
    s = AuditStore()
    ev = Event("C", 0, 1, UTTERANCE, speaker="agent", text="hello")
    assert s.ingest(ev).accepted
    forged = Event("C", 0, 1, UTTERANCE, speaker="agent", text="something else")
    r = s.ingest(forged)
    assert r.conflict and not r.accepted
    assert s.timeline("C")[0].text == "hello"
    assert s.conflicts == [("C", 0)]


def test_gap_detected():
    s = AuditStore()
    evs = sample_events(1)
    for ev in evs:
        if ev.seq != 3:
            s.ingest(ev)
    assert s.seq_gaps("C0") == [3]
    assert not s.is_complete("C0")


def _write_log(tmp_path):
    p = tmp_path / "audit.log"
    s = AuditStore(p)
    for ev in sample_events():
        s.ingest(ev)
    s.close()
    return p


def test_hash_chain_verifies(tmp_path):
    assert verify_log(_write_log(tmp_path)) == 18


def test_hash_chain_detects_edit(tmp_path):
    p = _write_log(tmp_path)
    lines = p.read_text().splitlines()
    rec = json.loads(lines[7])
    rec["event"]["text"] = "nothing to see here"
    lines[7] = json.dumps(rec, sort_keys=True)
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError, match="line 8"):
        verify_log(p)


def test_hash_chain_detects_deletion(tmp_path):
    p = _write_log(tmp_path)
    lines = p.read_text().splitlines()
    del lines[4]
    p.write_text("\n".join(lines) + "\n")
    with pytest.raises(IntegrityError):
        verify_log(p)


def test_reconciliation_reports_missing_and_unexpected():
    r = reconcile({"a", "b", "c"}, {"b", "c", "z"})
    assert r.missing == ["a"] and r.unexpected == ["z"] and not r.ok
    assert reconcile({"a"}, {"a"}).ok
