"""End-to-end run: simulate traffic, run all three lanes, score against labels."""
from __future__ import annotations

import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from . import detectors
from .audit import Auditor
from .events import TOOL_CALL, UTTERANCE, Event
from .findings import CRITICAL, SEVERITY, Finding, ReviewQueue
from .gateway import Gateway
from .grounding import PolicyIndex
from .simulate import Simulator
from .stats import clopper_pearson, percentile
from .store import AuditStore, reconcile, verify_log

POLICY_PATH = Path(__file__).resolve().parents[2] / "data" / "policies.json"


@dataclass
class BusFaults:
    dup_rate: float = 0.03        # at-least-once delivery duplicates
    window: int = 40              # events can arrive up to this far out of order
    drop_call_rate: float = 0.004 # whole call lost in transit, recovered from the outbox
    drop_event_rate: float = 0.0015  # single event lost for good -> must surface as INTEGRITY


def _deliver(events: list[Event], rng: random.Random, f: BusFaults) -> list[Event]:
    out = []
    for ev in events:
        out.append(ev)
        if rng.random() < f.dup_rate:
            out.append(ev)
    # bounded reordering: sort by position plus jitter
    keyed = [(i + rng.uniform(0, f.window), ev) for i, ev in enumerate(out)]
    keyed.sort(key=lambda x: x[0])
    return [ev for _, ev in keyed]


def run(n_calls: int = 3000, seed: int = 7, split: str = "holdout", noise: float = 0.08,
        out_dir: Path = Path("out"), faults: BusFaults | None = None) -> dict:
    faults = faults or BusFaults()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "audit.log"
    if log_path.exists():
        log_path.unlink()

    t_start = time.perf_counter()
    sim = Simulator(seed, split, noise)
    calls = sim.generate(n_calls)
    rng = random.Random(seed * 7919)

    # ---- Lane 1 + Lane 2, in call order (this is the live agent runtime)
    gw = Gateway()
    gw_lat: list[float] = []
    det_lat: list[float] = []
    verdicts = Counter()
    handoffs = 0
    outbox: dict[str, list[Event]] = {}
    for call in calls:
        live: list[Event] = []
        signals = []
        handed = False
        for ev in call.events:
            if ev.kind == TOOL_CALL and ev.seq in call.bypass_seqs:
                live.append(ev)                    # legacy path: never reaches the gateway
                continue
            v = gw.handle(ev)
            if v is not None:
                gw_lat.append(v.latency_ms)
                verdicts[v.decision] += 1
                ev = replace(ev, verdict=v.decision)
            if ev.kind == UTTERANCE:
                t0 = time.perf_counter()
                signals.extend(detectors.scan(ev))
                det_lat.append((time.perf_counter() - t0) * 1000)
                if not handed and detectors.risk(signals) >= detectors.HANDOFF_RISK:
                    handed = True
                    handoffs += 1
            live.append(ev)
        outbox[call.call_id] = live

    # ---- Lane 0: lossy, duplicating, reordering bus into the store
    lost_calls = {c.call_id for c in calls if rng.random() < faults.drop_call_rate}
    labels = {c.call_id: set(c.labels) for c in calls}
    stream = []
    for cid, evs in outbox.items():
        if cid in lost_calls:
            continue
        for ev in evs:
            if 0 < ev.seq < len(evs) - 1 and rng.random() < faults.drop_event_rate:
                labels[cid].add("INTEGRITY")       # gone for good: auditor must notice
                continue
            stream.append(ev)
    stream = _deliver(stream, rng, faults)

    store = AuditStore(log_path)
    dupes = 0
    for ev in stream:
        if store.ingest(ev).duplicate:
            dupes += 1
    cdr = set(outbox)                              # telephony's own list of calls
    recon_before = reconcile(cdr, set(store.calls()))
    for cid in recon_before.missing:               # replay from the outbox until acked
        for ev in outbox[cid]:
            store.ingest(ev)
    recon_after = reconcile(cdr, set(store.calls()))
    store.close()
    chain_records = verify_log(log_path)

    # ---- Lane 3: audit every call
    index = PolicyIndex.load(POLICY_PATH)
    auditor = Auditor(index, second_asr=sim.second_asr)
    queue = ReviewQueue()
    findings: list[Finding] = []
    t_audit = time.perf_counter()
    for cid in store.calls():
        fs = auditor.audit(cid, store.timeline(cid), store.seq_gaps(cid), store.is_complete(cid))
        for f in fs:
            queue.push(f)
        findings.extend(fs)
    audit_s = time.perf_counter() - t_audit
    total_s = time.perf_counter() - t_start

    with open(out_dir / "findings.jsonl", "w", encoding="utf-8") as fh:
        for f in findings:
            fh.write(json.dumps(f.to_dict()) + "\n")

    report = _score(labels, findings)
    report.update({
        "config": {"calls": n_calls, "seed": seed, "split": split, "asr_noise": noise,
                   "bus_faults": faults.__dict__},
        "ingest": {
            "events_delivered": len(stream), "duplicates_dropped": dupes,
            "events_stored": chain_records, "hash_chain_verified": True,
            "id_conflicts": len(store.conflicts),
            "calls_lost_in_transit": recon_before.missing.__len__(),
            "reconciliation_after_replay_ok": recon_after.ok,
        },
        "hot_path": {
            "decisions": dict(verdicts),
            "gateway_latency_ms": {q: round(percentile(gw_lat, q), 4) for q in (50, 95, 99)},
            "gateway_latency_max_ms": round(max(gw_lat), 4) if gw_lat else 0.0,
        },
        "warm_path": {
            "detector_latency_ms": {q: round(percentile(det_lat, q), 4) for q in (50, 95, 99)},
            "live_handoffs": handoffs,
        },
        "cold_path": {"second_asr_requests": auditor.second_asr_calls,
                      "review_queue": len(queue),
                      "audit_seconds": round(audit_s, 2),
                      "calls_per_second": round(len(store.calls()) / audit_s, 1)},
        "wall_seconds": round(total_s, 2),
    })
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _score(labels: dict[str, set[str]], findings: list[Finding]) -> dict:
    flagged: dict[str, set[str]] = defaultdict(set)
    auto: dict[str, set[str]] = defaultdict(set)
    for f in findings:
        if f.flagged:
            flagged[f.call_id].add(f.category)
        if f.status == "confirmed":
            auto[f.call_id].add(f.category)

    per_cat = {}
    crit_tp = crit_n = 0
    for cat in sorted(SEVERITY):
        tp = fn = fp = auto_fp = auto_tp = 0
        for cid, lab in labels.items():
            got = cat in flagged.get(cid, ())
            if cat in lab:
                tp += got
                fn += not got
            else:
                fp += got
            if cat in auto.get(cid, ()):
                if cat in lab:
                    auto_tp += 1
                else:
                    auto_fp += 1
        n = tp + fn
        lo, hi = clopper_pearson(tp, n)
        per_cat[cat] = {
            "severity": SEVERITY[cat], "positives": n, "tp": tp, "fn": fn, "fp": fp,
            "recall": round(tp / n, 4) if n else None,
            "recall_ci95": [round(lo, 4), round(hi, 4)],
            "precision_flagged": round(tp / (tp + fp), 4) if tp + fp else None,
            "auto_confirmed": auto_tp + auto_fp,
            "precision_auto_confirmed": round(auto_tp / (auto_tp + auto_fp), 4) if auto_tp + auto_fp else None,
        }
        if SEVERITY[cat] == CRITICAL:
            crit_tp += tp
            crit_n += n
    lo, hi = clopper_pearson(crit_tp, crit_n)
    return {
        "per_category": per_cat,
        "critical": {"positives": crit_n, "detected": crit_tp,
                     "recall": round(crit_tp / crit_n, 4) if crit_n else None,
                     "recall_ci95": [round(lo, 4), round(hi, 4)]},
        "status_counts": dict(Counter(f.status for f in findings)),
    }
