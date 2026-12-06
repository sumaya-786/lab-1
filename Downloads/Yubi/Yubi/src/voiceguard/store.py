"""Lane 0: ingest and integrity.

The upstream bus delivers at-least-once, so the same event can show up twice
and events can arrive out of order. The store turns that into exactly-once
by keying on (call_id, seq). Every accepted record is hash-chained to the
previous one, so editing or deleting a line in the log breaks verification.

In production this sits on Kafka transactions + an object-lock (WORM) bucket.
Here it is an append-only JSONL file, which is enough to test the logic.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .events import CALL_END, CALL_START, Event

GENESIS = "0" * 64


class IntegrityError(Exception):
    pass


@dataclass
class IngestResult:
    accepted: bool
    duplicate: bool = False
    conflict: bool = False


def _chain_hash(prev: str, event_digest: str) -> str:
    return hashlib.sha256((prev + event_digest).encode()).hexdigest()


class AuditStore:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        self._seen: dict[tuple[str, int], str] = {}   # key -> event digest
        self._by_call: dict[str, dict[int, Event]] = {}
        self.head = GENESIS
        self.count = 0
        self.conflicts: list[tuple[str, int]] = []
        self._fh = open(self.path, "a", encoding="utf-8") if self.path else None

    def close(self) -> None:
        if self._fh:
            self._fh.close()
            self._fh = None

    def ingest(self, ev: Event) -> IngestResult:
        key = ev.key()
        d = ev.digest()
        prior = self._seen.get(key)
        if prior is not None:
            if prior == d:
                return IngestResult(accepted=False, duplicate=True)
            # Same key, different payload: someone rewrote history upstream.
            # Keep the first copy, record the conflict, never overwrite.
            self.conflicts.append(key)
            return IngestResult(accepted=False, conflict=True)

        self.head = _chain_hash(self.head, d)
        self._seen[key] = d
        self._by_call.setdefault(ev.call_id, {})[ev.seq] = ev
        self.count += 1
        if self._fh:
            rec = {"event": ev.to_dict(), "hash": self.head}
            self._fh.write(json.dumps(rec, sort_keys=True) + "\n")
        return IngestResult(accepted=True)

    def calls(self) -> list[str]:
        return sorted(self._by_call)

    def timeline(self, call_id: str) -> list[Event]:
        return [e for _, e in sorted(self._by_call.get(call_id, {}).items())]

    def seq_gaps(self, call_id: str) -> list[int]:
        seqs = sorted(self._by_call.get(call_id, {}))
        if not seqs:
            return []
        have = set(seqs)
        return [s for s in range(0, seqs[-1] + 1) if s not in have]

    def is_complete(self, call_id: str) -> bool:
        tl = self.timeline(call_id)
        return (bool(tl) and tl[0].kind == CALL_START
                and any(e.kind == CALL_END for e in tl) and not self.seq_gaps(call_id))


def verify_log(path: Path) -> int:
    """Recompute the hash chain of a log file. Returns the record count or
    raises IntegrityError at the first line that does not match."""
    head = GENESIS
    n = 0
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            rec = json.loads(line)
            ev = Event.from_dict(rec["event"])
            head = _chain_hash(head, ev.digest())
            if head != rec["hash"]:
                raise IntegrityError(f"hash chain broken at line {lineno}")
            n += 1
    return n


@dataclass
class Reconciliation:
    started: int
    audited: int
    missing: list[str]       # started per telephony, never audited
    unexpected: list[str]    # audited, but telephony has no record

    @property
    def ok(self) -> bool:
        return not self.missing and not self.unexpected


def reconcile(started_ids: set[str], audited_ids: set[str]) -> Reconciliation:
    """calls started (from the telephony CDR feed) must equal calls audited.
    A gap is an alert, never a silent drop."""
    return Reconciliation(
        started=len(started_ids),
        audited=len(audited_ids),
        missing=sorted(started_ids - audited_ids),
        unexpected=sorted(audited_ids - started_ids),
    )
