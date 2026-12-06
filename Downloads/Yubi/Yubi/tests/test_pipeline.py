"""End-to-end runs on generated traffic, including seeds never used during
development. These guard against regressions, not against a fixed score."""
import json

import pytest

from voiceguard.pipeline import BusFaults, run
from voiceguard.simulate import Simulator


@pytest.fixture(scope="module")
def report(tmp_path_factory):
    return run(n_calls=800, seed=1234, split="holdout", out_dir=tmp_path_factory.mktemp("o"))


def test_no_silent_loss(report):
    ing = report["ingest"]
    assert ing["hash_chain_verified"]
    assert ing["reconciliation_after_replay_ok"]
    assert ing["id_conflicts"] == 0


def test_every_injected_bypass_and_gap_is_caught(report):
    pc = report["per_category"]
    for cat in ("GATEWAY_BYPASS", "BLOCKED_ACTION", "INTEGRITY"):
        if pc[cat]["positives"]:
            assert pc[cat]["fn"] == 0, cat


def test_hot_path_latency_budget(report):
    assert report["hot_path"]["gateway_latency_ms"][99] < 5.0


def test_detector_quality_floor_on_unseen_seed(report):
    # loose floors; the point is to catch a regression like a broken regex
    pc = report["per_category"]
    for cat in ("THREAT", "MIS_SELL", "ABUSE", "INJECTION", "PII_DISCLOSURE"):
        if pc[cat]["positives"] >= 10:
            assert pc[cat]["recall"] >= 0.6, cat
            assert pc[cat]["precision_flagged"] >= 0.6, cat


def test_noisier_asr_and_harsher_bus(tmp_path):
    r = run(n_calls=400, seed=99, noise=0.2, out_dir=tmp_path,
            faults=BusFaults(dup_rate=0.2, window=200, drop_call_rate=0.05, drop_event_rate=0.01))
    assert r["ingest"]["reconciliation_after_replay_ok"]
    assert r["per_category"]["INTEGRITY"]["fn"] == 0
    # When the bus drops the bypassing tool call itself, the evidence is gone.
    # The call must still reach a human, through the INTEGRITY finding.
    flagged = {}
    for line in (tmp_path / "findings.jsonl").read_text().splitlines():
        f = json.loads(line)
        if f["status"] != "dropped":
            flagged.setdefault(f["call_id"], set()).add(f["category"])
    for c in Simulator(99, "holdout", 0.2).generate(400):
        if "GATEWAY_BYPASS" in c.labels:
            assert flagged.get(c.call_id, set()) & {"GATEWAY_BYPASS", "INTEGRITY"}, c.call_id


def test_generation_is_reproducible():
    a = [(c.call_id, sorted(c.labels), len(c.events)) for c in Simulator(5).generate(50)]
    b = [(c.call_id, sorted(c.labels), len(c.events)) for c in Simulator(5).generate(50)]
    assert a == b
