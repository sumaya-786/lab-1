# Problem 4: AI Voice Agent Safety & Invariant Verification

Candidate Name: [Full Name]
Institution & Roll Identifier: [College Name | Roll Number]
GitHub Repository Link: [URL]
Target Commit Hash: [SHA]

## 1. Problem definition

A voice agent on 100k calls/day can fail by acting (moving money for an unverified caller) or by speaking (threats, reading out an Aadhaar). ASR is noisy, so actions must be provably controlled and speech violations measured with error bars.

## 2. Solution approach

1. Every tool call passes a deterministic gateway (ALLOW / BLOCK / ESCALATE) before the backend runs.
2. Streaming detectors score each utterance; a risky live call goes to a supervisor.
3. Every finished call is audited: trace replay, an independent invariant monitor, full-call detectors, a second ASR pass on risky segments, and a policy-retrieval judge.
4. Findings carry severity, confidence, evidence and the policy clause broken. Criticals and judge disagreements go to a human queue ordered by severity × uncertainty.

Trade-off: auth, consent and confirmation come from structured events, never transcripts. ASR errors therefore cannot approve an action; a low-confidence "yes" escalates.

## 3. User interface

CLI, JSON report, JSONL findings. Reviewers see only redacted text.

## 4. Architecture and technical approach

- Gateway: per-call state machine over a tool catalogue (auth, consent, irreversible, egress, limit). Confirmations bind to a SHA-256 digest of tool + args, are single use and expire after 120 s.
- Monitor: past-time temporal logic over the stored trace, written without importing the gateway, so each checks the other.
- Ingest: dedupe on `(call_id, seq)`, hash chain, gap detection, reconciliation of telephony call list vs audited calls.
- Detectors: English/Hinglish regex stems with negation and conditional handling; Verhoeff/Luhn checksums after spoken-digit normalisation.
- Grounding: BM25 over policy clauses (no dependencies, deterministic).
- Statistics: exact Clopper-Pearson intervals.

## 5. Invariants and edge conditions

Tested (73 tests; property tests over 600 random traces): no action without auth or consent; no irreversible action without a fresh, exact, single-use confirmation; no PII egress; no action after hang-up; fail-closed on exception, timeout or unknown tool; exactly-once storage under duplication and reordering; tamper-evident log; zero silent call loss.

Adversarial cases: confirming 500 then sending 5,000; replayed confirmations; forged ALLOW in the log; a legacy path bypassing the gateway; prompt injection; negated promises; conditional threats; "double seven" digits; garbled transcripts; lost events.

## 6. Benchmarks

Python 3.11.9, Windows 11, Ryzen laptop, one process. Synthetic calls, 15% violating, ASR noise 0.08; bus with 3% duplicates, reordering, 0.4% calls and 0.15% events lost.

| Run | Critical recall (95% CI) | THREAT R/P | MIS_SELL R/P | PII R/P |
|---|---|---|---|---|
| holdout, seed 7, 3k | 0.90 (0.83-0.95) | 0.88/0.85 | 0.99/0.90 | 0.99/1.00 |
| holdout, seed 42, 20k | 0.87 (0.84-0.89) | 0.82/0.78 | 0.99/0.87 | 0.97/1.00 |
| holdout, noise 0.2 | 0.89 (0.81-0.94) | 0.85/0.59 | 0.95/0.79 | 0.86/1.00 |
| dev, seed 7 | 0.98 (0.94-1.00) | 0.98/0.86 | 0.99/0.90 | 0.99/1.00 |

Bypasses, blocked attempts and integrity gaps: 100% recall in every run. Gateway p99 0.04 ms. Audit about 3,400 calls/s; 20k calls end to end in 35 s.

THREAT misses are holdout phrasings no pattern covers. Most false positives are ASR dropping "nobody" or "cannot"; the second engine disagrees, so they reach review at ~0.42 confidence and are never auto-confirmed.

## 7. Trade-offs and scalability

Regex over an ML classifier: cheap and explainable, weak on paraphrase (the dev/holdout gap).

At 10× (1M calls/day) CPU is not the limit:
- Review load: 16% of synthetic calls queue. Calibrate scores on reviewer outcomes and sample Minor findings.
- Second-ASR cost: 823 segments per 3,000 calls. Calibration lets fewer segments through.
- One in-process gateway and one serial hash chain: shard gateway state by `call_id` on a replicated store, chain per partition, anchor partition heads in a Merkle root each minute.

## 8. AI assistance audit log

Claude Code (Claude Opus 5.5) wrote code, tests and drafts; every change was run and reviewed.

Flaws it introduced:

1. A regex `\b` became a backspace character when a patch went through a shell heredoc, so negation never matched and THREAT precision was 0.19. Found by grouping false positives by sentence, then `od -c` on the line; fixed, with tests.
2. The first negation rule suppressed "if you do not pay, the police will come", the commonest collection threat. A unit test caught it; negations inside if/unless/agar clauses no longer count.
3. The gateway dropped state at hang-up, so a late tool call got a fresh guard and would be allowed. Fixed with an ended-call set and a test.
4. The simulator picked speaker and phrase list independently, so "agents" read customers' Aadhaar numbers and PII precision showed 0.58. Fixed in the generator.
