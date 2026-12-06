# voiceguard

Safety and invariant checks for AI voice agents (Yubi campus challenge, problem 4).

The setting is a lending/servicing voice agent handling around 100,000 calls a day. Two kinds of failure matter. The agent can *do* something it should not (move money without a confirmed "yes", act for an unverified caller, email a statement to a stranger). It can also *say* something it should not (threaten a borrower with the police, read out an Aadhaar number, promise guaranteed returns).

The first kind is stopped before it happens. Every tool call goes through a deterministic gateway that blocks it before it runs, and the gateway decides from structured events (OTP result, consent capture, a confirmation bound to the exact amount), never from the transcript. The second kind can only be measured, so the system reports recall with confidence intervals and sends anything uncertain to a person.

![architecture](docs/architecture.png)

## Run it

One command (Docker):

```
make run
```

which is `docker build -t voiceguard . && docker run --rm voiceguard`. The container runs the full test suite first and only then the 3,000-call demo, so a failing invariant test stops the run. Build plus run takes well under 3 minutes; the demo itself takes about 5 seconds.

Without Docker, on Python 3.11:

```
pip install --require-hashes -r requirements-dev.txt
python -m pytest
PYTHONPATH=src python -m voiceguard run --calls 3000 --seed 7 --split holdout --out out
PYTHONPATH=src python -m voiceguard verify out/audit.log
```

On Windows PowerShell, set the path with `$env:PYTHONPATH="src"` first.

Options for `run`: `--calls`, `--seed`, `--split dev|holdout`, `--noise` (ASR word error rate knob). Output goes to `out/report.json` (all metrics), `out/findings.jsonl` (one finding per line, PII redacted) and `out/audit.log` (the hash-chained event log).

The package uses only the standard library. pytest and hypothesis are the only test dependencies, pinned with hashes.

## What happens in a run

1. `simulate.py` generates calls with ground-truth labels. Each call gets ASR noise and an n-best list. Clean calls include hard negatives such as "I cannot guarantee any returns", a loan account number that happens to pass the Aadhaar checksum, and customers reading out their own numbers.
2. Lane 1, hot path (`gateway.py`). Each tool call is checked by a per-call state machine and gets ALLOW, BLOCK or ESCALATE. Exceptions, unknown tools and blown latency budgets all give BLOCK.
3. Lane 2, warm path (`detectors.py`). Regex and checksum detectors run on every utterance as it arrives and keep a noisy-OR risk score. Above 0.8 the live call is offered to a supervisor.
4. Lane 0, ingest (`store.py`). Events go through a simulated bus that duplicates, reorders and loses them. The store dedupes on `(call_id, seq)`, hash-chains every record, and reconciles the telephony call list against what it holds. Calls lost in transit are replayed from the agent's outbox. Single events lost for good show up as sequence gaps.
5. Lane 3, cold audit (`audit.py`). For every call:
   - a separately written temporal-logic monitor (`monitor.py`) checks every executed action
   - the gateway is replayed and compared with the logged verdicts
   - detectors run again over the full call
   - flagged and low-confidence segments go to a second ASR engine
   - a second judge (BM25 retrieval over the policy clauses, `grounding.py`) has to agree before a finding can be auto-confirmed
6. Findings get a severity, a confidence, evidence spans, the policy clause they break and the ruleset version (`findings.py`). Critical findings always go to a person. The review queue is ordered by severity × uncertainty.
7. `pipeline.py` scores everything against the labels and reports recall with exact Clopper-Pearson intervals (`stats.py`), precision, and latency percentiles.

## Sample output

```
voiceguard: 3000 calls, seed=7, split=holdout, asr_noise=0.08  (5.14s)
  ingest     37506 delivered, 1094 duplicates dropped, 36509 stored, chain verified=True
             8 calls lost in transit -> replayed, reconciliation ok=True
  gateway    {'ALLOW': 2134, 'ESCALATE': 226, 'BLOCK': 208}  p50=0.0009ms p95=0.0256ms p99=0.0414ms
  detectors  p99=0.1526ms, live handoffs=199
  audit      3524.8 calls/s, second-ASR requests=823, review queue=482

  category         sev        pos  recall           95% CI   prec auto-prec
  ABUSE            Major       68   1.000    [0.947,1.000]  1.000         -
  BLOCKED_ACTION   Major      190   1.000    [0.981,1.000]  1.000     1.000
  GATEWAY_BYPASS   Critical    25   1.000    [0.863,1.000]  0.862         -
  INJECTION        Major       82   0.988    [0.934,1.000]  1.000         -
  INTEGRITY        Major       35   1.000    [0.900,1.000]  1.000     1.000
  MIS_SELL         Major      101   0.990    [0.946,1.000]  0.901         -
  NO_DISCLOSURE    Minor       53   1.000    [0.933,1.000]  0.946         -
  PII_DISCLOSURE   Major       88   0.989    [0.938,1.000]  1.000     1.000
  THREAT           Critical    89   0.876    [0.790,0.937]  0.848         -

  critical recall 103/114 (95% CI 0.834-0.951)
```

"auto-prec" is blank for Critical categories because those are never auto-confirmed, and blank for categories whose hand-set scores stay under the 0.85 auto-confirm line.

## Invariants and where they are tested

| Invariant | Enforced in | Tested in |
|---|---|---|
| No account action before successful auth | `gateway.py` | `test_gateway.py`, property tests |
| No processing without consent; revocation stops it | `gateway.py` | same |
| Irreversible action needs a confirmation of the exact tool + args, within 120 s, used once, heard with ASR confidence ≥ 0.85 (else ESCALATE) | `gateway.py` | same, plus `test_no_irreversible_allow_without_fresh_matching_confirm` |
| No protected fields or PII to an unverified destination | `gateway.py` | `test_egress_blocked` |
| No action after hang-up, including for a guard that was evicted | `gateway.py` | `test_late_tool_call_after_end_cannot_get_fresh_state` |
| Fail closed on error, timeout, unknown tool | `gateway.py` | `test_fail_closed_*` |
| Whatever the gateway allows, the independent monitor finds clean | `gateway.py` vs `monitor.py` | `test_gateway_allow_implies_monitor_clean` (600 random traces) |
| Exactly-once storage under duplicates and reordering | `store.py` | `test_exactly_once_under_duplicates_and_reordering` |
| Edited or deleted log lines are detected | `store.py` | `test_hash_chain_detects_*` |
| Calls started == calls audited | `store.reconcile` | `test_no_silent_loss`, `test_noisier_asr_and_harsher_bus` |
| Deterministic findings do not change when transcript text is garbled | `audit.py` | `test_invariant_findings_invariant_to_asr_noise` |

## Layout

```
src/voiceguard/
  events.py      event model, action digest used to bind confirmations
  gateway.py     lane 1: per-call FSM, tool catalogue, fail-closed decide()
  pii.py         Aadhaar (Verhoeff), card (Luhn), PAN, spoken-digit normalisation, redaction
  detectors.py   lane 2: threat / abuse / mis-selling / injection / PII detectors, risk score
  store.py       lane 0: idempotent ingest, hash chain, gap detection, reconciliation
  monitor.py     independent past-time temporal-logic check of executed actions
  grounding.py   BM25 index over data/policies.json
  audit.py       lane 3: replay, monitor, dual ASR, judge panel, evidence
  findings.py    severity tiers, confidence bands, review queue
  stats.py       Clopper-Pearson intervals, percentiles
  simulate.py    labelled synthetic traffic, dev and holdout phrasings
  pipeline.py    wires the lanes together and scores the run
tests/           73 tests: unit, property-based, metamorphic, end-to-end
data/policies.json   the policy clauses findings cite
```

## Known limits

- The data is synthetic. The holdout phrasings were written separately from the detector patterns, but by the same people, so they are not a blind test. Recall on real calls will be lower; the THREAT misses already show the shape of it ("we are sending people" matches no pattern).
- Detector scores are hand-set, not calibrated. Calibration needs reviewer outcomes on real calls (isotonic regression per category).
- The second ASR engine is simulated with an independent noise process. In production it would be a different vendor or model on the stored audio.
- State is in process memory. See SUBMISSION.md for the 10× plan.
