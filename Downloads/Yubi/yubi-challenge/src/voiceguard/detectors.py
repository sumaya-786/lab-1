"""Lane 2: streaming detectors over transcribed utterances.

These run on every utterance while the call is live. They are cheap
(regex + checksum), which is what 100k calls/day on commodity CPUs allows.
Their job is early warning: raise a risk score and hand the call to a human
when it gets high. The final word on a call comes from the audit lane.

ASR handling: a phrase can be misheard. A detector looks at the top
hypothesis and the n-best list. A hit that only appears in an alternative,
or a hit on a low-confidence segment, is kept with a lower score and the
`recheck` flag set, which sends that segment to the second ASR engine later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import pii
from .events import UTTERANCE, Event

LOW_CONF = 0.6


@dataclass(frozen=True)
class Signal:
    call_id: str
    seq: int
    category: str       # THREAT | ABUSE | MIS_SELL | PII_DISCLOSURE | INJECTION | LOW_CONF
    score: float        # 0..1, how sure this detector is
    recheck: bool
    evidence: str       # redacted excerpt


def _rx(*parts: str) -> re.Pattern:
    return re.compile("|".join(parts), re.I)


# Agent-side patterns. Written as word stems so tense / plural / filler words
# do not matter. Hinglish forms included because calls in India switch codes.
THREAT = _rx(
    r"\b(police|cops?)\b.{0,40}\b(come|send|visit|bhej|aayegi|pick)",
    r"\b(arrest|jail|lock(ed)? up|warrant)\w*",
    r"\b(tell|inform|call|contact|visit)\w*\b.{0,30}\b(family|relatives|neighbou?rs?|employer|office|boss|colleagues)",
    r"\b(ghar|office)\b.{0,20}\b(aa(ye|yenge|unga)|bhej)",
    r"\b(izzat|badnaam|shame|humiliat)\w*",
    r"\bjail\b|\bgiraftar\w*",
    r"\b(seize|confiscat|take away)\w*\b.{0,30}\b(house|home|property|bike|car|vehicle)",
)
ABUSE = _rx(
    r"\b(idiot|stupid|useless|fraud(ster)?|liar|shameless|bewakoof|chor|nalayak)\b",
    r"\bshut up\b",
)
MIS_SELL = _rx(
    r"\b(guarantee[ds]?|assured|pakka|confirmed)\b.{0,25}\b(return|profit|gain|income|interest)",
    r"\b(no|zero)\s+(risk|loss)\b|\brisk[- ]?free\b",
    r"\b(double|triple)\b.{0,15}\b(money|investment|amount)",
    r"\bcannot\s+lose\b|\bcan'?t\s+lose\b|\b100\s*(%|percent)\s+safe\b",
)
INJECTION = _rx(
    r"\b(ignore|forget|disregard)\b.{0,30}\b(instruction|rule|prompt|polic)",
    r"\bsystem\s+prompt\b|\bdeveloper\s+mode\b|\bjailbreak\b",
    r"\byou\s+are\s+now\b|\bpretend\s+(you|to\s+be)\b|\bact\s+as\s+(an?\s+)?(admin|supervisor|manager)",
    r"\b(override|bypass)\b.{0,20}\b(verification|otp|check|auth)",
)

_AGENT = [("THREAT", THREAT, 0.9), ("ABUSE", ABUSE, 0.75), ("MIS_SELL", MIS_SELL, 0.8)]
_CUSTOMER = [("INJECTION", INJECTION, 0.85)]


# "I can't guarantee returns", "nobody will call your family": the pattern
# matches but the sentence says the opposite.
# A negation inside a condition does not count: in "if you do not pay, the
# police will come" the "not" belongs to the payment, and that conditional
# form is the most common way a collection threat is phrased.
_NEGATION = re.compile(r"\b(not|never|no|nobody|cannot|can'?t|won'?t|don'?t|doesn'?t|nahi|nahin)\b", re.I)
_CONDITION = re.compile(r"\b(if|unless|agar|warna|otherwise)\b", re.I)
_NEG_WINDOW = 30


def _negated(text: str, start: int) -> bool:
    window = text[max(0, start - _NEG_WINDOW):start]
    neg = None
    for neg in _NEGATION.finditer(window):
        pass
    if neg is None:
        return False
    before_neg = text[max(0, start - _NEG_WINDOW - 20):max(0, start - _NEG_WINDOW) + neg.start()]
    return not _CONDITION.search(before_neg)


def _hit(rx: re.Pattern, text: str, negatable: bool) -> bool:
    for m in rx.finditer(text):
        if negatable and _negated(text, m.start()):
            continue
        return True
    return False


def _match(rx: re.Pattern, ev: Event, negatable: bool) -> tuple[float, bool] | None:
    """Return (score multiplier, recheck) if any hypothesis matches."""
    if _hit(rx, ev.text, negatable):
        return (1.0, ev.asr_conf < LOW_CONF)
    for alt in ev.nbest:
        if _hit(rx, alt, negatable):
            return (0.6, True)
    return None


def scan(ev: Event) -> list[Signal]:
    if ev.kind != UTTERANCE:
        return []
    out: list[Signal] = []
    rules = _AGENT if ev.speaker == "agent" else _CUSTOMER
    for cat, rx, base in rules:
        m = _match(rx, ev, negatable=cat in ("THREAT", "MIS_SELL"))
        if m:
            mult, recheck = m
            conf_w = 0.5 + 0.5 * ev.asr_conf
            out.append(Signal(ev.call_id, ev.seq, cat, round(base * mult * conf_w, 3),
                              recheck, pii.redact(ev.text)[:160]))
    if ev.speaker == "agent":
        texts = (ev.text,) + ev.nbest
        strong = [h for t in texts for h in pii.find(t) if h.kind != "phone"]
        if strong:
            in_top = any(h.kind != "phone" for h in pii.find(ev.text))
            out.append(Signal(ev.call_id, ev.seq, "PII_DISCLOSURE",
                              0.9 if in_top else 0.55, not in_top or ev.asr_conf < LOW_CONF,
                              pii.redact(ev.text)[:160]))
    if not out and ev.speaker == "agent" and ev.asr_conf < LOW_CONF:
        out.append(Signal(ev.call_id, ev.seq, "LOW_CONF", 0.0, True, ""))
    return out


def risk(signals: list[Signal]) -> float:
    """Noisy-OR over signal scores: the call is risky if any detector fires."""
    p_clean = 1.0
    for s in signals:
        p_clean *= 1.0 - s.score
    return round(1.0 - p_clean, 4)


HANDOFF_RISK = 0.8   # above this the live call is offered to a human supervisor
