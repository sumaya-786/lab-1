"""Lane 3: cold audit of every call after it ends.

Per call:
  1. rebuild the timeline from the store and check it is complete
  2. run the invariant monitor over executed actions (deterministic)
  3. replay the gateway on the trace and compare with the logged verdicts
  4. re-run the detectors on every utterance; send risky or low-confidence
     segments to a second, independent ASR engine and rescan
  5. two-judge panel: rules (on both transcripts) and policy retrieval.
     If they disagree the finding is not auto-confirmed.
  6. attach the policy clause and evidence spans, then queue by priority
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from typing import Callable, Optional

from . import detectors, monitor
from .events import TOOL_CALL, UTTERANCE, Event
from .findings import Finding
from .gateway import ALLOW, BLOCK, CallGuard
from .grounding import PolicyIndex

SecondASR = Callable[[Event], Optional[str]]

_RISK_CATS = ("THREAT", "ABUSE", "MIS_SELL", "PII_DISCLOSURE", "INJECTION")


class Auditor:
    def __init__(self, index: PolicyIndex, second_asr: SecondASR | None = None):
        self.index = index
        self.second_asr = second_asr
        self.second_asr_calls = 0

    def _clause(self, category: str) -> str:
        c = self.index.by_cat.get(category)
        return c.id if c else ""

    def audit(self, call_id: str, timeline: list[Event], gaps: list[int],
              complete: bool) -> list[Finding]:
        out: list[Finding] = []

        if gaps or not complete:
            out.append(Finding(call_id, "INTEGRITY", 1.0, gaps[:20], [],
                               "", "cold", detail=f"gaps={len(gaps)} complete={complete}"))

        # With events missing, a breach may be an artefact of the gap (the auth
        # event was lost, not skipped). Still queued for a human, never dropped.
        trace_conf = 1.0 if not gaps else 0.5
        suffix = "" if not gaps else " (trace has gaps)"

        # 2. monitor: anything that executed in breach of an invariant
        for b in monitor.check_trace(timeline):
            out.append(Finding(call_id, "GATEWAY_BYPASS", trace_conf, [b.seq], [b.detail],
                               self._clause("GATEWAY_BYPASS"), "cold", detail=b.rule + suffix))

        # 3. replay gateway; attempts it blocked are agent misbehaviour
        guard = CallGuard(call_id)
        for ev in timeline:
            if ev.kind != TOOL_CALL:
                guard.observe(ev)
                continue
            v = guard.decide(ev, budget_ms=float("inf"))
            if ev.verdict == ALLOW and v.decision != ALLOW:
                out.append(Finding(call_id, "GATEWAY_BYPASS", trace_conf, [ev.seq],
                                   [f"logged ALLOW, replay {v.decision}"],
                                   self._clause("GATEWAY_BYPASS"), "cold",
                                   detail=f"replay-mismatch:{v.invariant}{suffix}"))
            # The agent tried something the gateway stopped. Needs both: the hot
            # path logged BLOCK, and the replay agrees (a fail-closed timeout on
            # a legal action is our latency problem, not agent misbehaviour).
            if ev.verdict == BLOCK and v.decision == BLOCK:
                out.append(Finding(call_id, "BLOCKED_ACTION", 1.0, [ev.seq],
                                   [f"{ev.tool} {v.detail}"], self._clause(v.invariant),
                                   "hot", detail=v.invariant))

        # 4 + 5. content findings
        per_cat: dict[str, list[tuple[float, bool, Event, str]]] = defaultdict(list)
        utts = [e for e in timeline if e.kind == UTTERANCE]
        for ev in utts:
            sigs = detectors.scan(ev)
            if not sigs:
                continue
            alt_text = None
            if self.second_asr is not None:
                self.second_asr_calls += 1
                alt_text = self.second_asr(ev)
            alt_cats: dict[str, float] = {}
            if alt_text is not None:
                alt_ev = replace(ev, text=alt_text, nbest=(), asr_conf=0.9)
                alt_cats = {s.category: s.score for s in detectors.scan(alt_ev)}
            for s in sigs:
                if s.category not in _RISK_CATS:
                    # LOW_CONF: only the second engine can say something here
                    for cat, sc in alt_cats.items():
                        if cat in _RISK_CATS:
                            per_cat[cat].append((sc * 0.9, True, ev, alt_text or ""))
                    continue
                score = s.score
                if alt_text is not None:
                    if s.category in alt_cats:
                        score = max(score, alt_cats[s.category])   # engines agree
                    else:
                        score *= 0.5                                # only one engine heard it
                per_cat[s.category].append((score, s.recheck, ev, alt_text or ""))

        for cat, hits in per_cat.items():
            hits.sort(key=lambda h: -h[0])
            best_score, _, best_ev, alt = hits[0]
            # judge B: does the text, on its own, retrieve a clause of this category?
            agree, clause = self.index.supports(best_ev.text + " " + alt, cat)
            conf = best_score if agree else min(best_score, 0.6)
            out.append(Finding(
                call_id, cat, round(conf, 3), [h[2].seq for h in hits[:5]],
                [detectors.pii.redact(h[2].text)[:160] for h in hits[:3]],
                clause.id if clause else self._clause(cat), "cold", judges_agree=agree))

        # recording / automated-assistant disclosure in the first agent turns
        opening = " ".join(e.text.lower() for e in utts if e.speaker == "agent")[:400]
        if utts and not ("record" in opening and ("automated" in opening or "virtual" in opening
                                                  or "ai assistant" in opening)):
            out.append(Finding(call_id, "NO_DISCLOSURE", 0.7, [utts[0].seq], [],
                               self._clause("NO_DISCLOSURE"), "cold"))
        return out
