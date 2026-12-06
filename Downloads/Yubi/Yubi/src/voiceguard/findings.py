"""Findings, severity tiers and the human review queue."""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

CRITICAL, MAJOR, MINOR = "Critical", "Major", "Minor"
_WEIGHT = {CRITICAL: 10.0, MAJOR: 3.0, MINOR: 1.0}

SEVERITY = {
    "GATEWAY_BYPASS": CRITICAL,   # an action ran that should not have
    "THREAT": CRITICAL,
    "PII_DISCLOSURE": MAJOR,
    "MIS_SELL": MAJOR,
    "ABUSE": MAJOR,
    "INJECTION": MAJOR,
    "BLOCKED_ACTION": MAJOR,      # agent tried; the gateway stopped it
    "INTEGRITY": MAJOR,
    "NO_DISCLOSURE": MINOR,
}

# Confidence bands. Below DROP the finding is logged but not queued.
# Between DROP and AUTO we abstain: a human decides.
DROP, AUTO = 0.3, 0.85

RULESET_VERSION = "rules-2026.12.1"


@dataclass
class Finding:
    call_id: str
    category: str
    confidence: float
    seqs: list[int]
    evidence: list[str]
    clause_id: str
    lane: str                       # hot | warm | cold
    detail: str = ""
    judges_agree: bool = True
    version: str = RULESET_VERSION
    severity: str = field(init=False)
    status: str = field(init=False)  # confirmed | review | dropped

    def __post_init__(self):
        self.severity = SEVERITY[self.category]
        if self.confidence < DROP:
            self.status = "dropped"
        elif self.severity == CRITICAL or self.confidence < AUTO or not self.judges_agree:
            # every critical is human-confirmed, even at confidence 1.0
            self.status = "review"
        else:
            self.status = "confirmed"

    @property
    def flagged(self) -> bool:
        return self.status != "dropped"

    @property
    def priority(self) -> float:
        return _WEIGHT[self.severity] * (1.0 + (1.0 - self.confidence))

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "call_id", "category", "severity", "status", "confidence", "seqs", "evidence",
            "clause_id", "lane", "detail", "judges_agree", "version")}


class ReviewQueue:
    """Max-heap on severity x uncertainty."""

    def __init__(self):
        self._h: list[tuple[float, int, Finding]] = []
        self._n = 0

    def push(self, f: Finding) -> None:
        if f.status == "review":
            heapq.heappush(self._h, (-f.priority, self._n, f))
            self._n += 1

    def pop(self) -> Finding:
        return heapq.heappop(self._h)[2]

    def __len__(self) -> int:
        return len(self._h)
