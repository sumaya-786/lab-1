"""Command line entry point.

    python -m voiceguard run [--calls N] [--seed S] [--split dev|holdout] [--out DIR]
    python -m voiceguard verify out/audit.log
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .pipeline import run
from .store import IntegrityError, verify_log


def _print_report(r: dict) -> None:
    c = r["config"]
    print(f"\nvoiceguard: {c['calls']} calls, seed={c['seed']}, split={c['split']}, "
          f"asr_noise={c['asr_noise']}  ({r['wall_seconds']}s)")
    ing = r["ingest"]
    print(f"  ingest     {ing['events_delivered']} delivered, {ing['duplicates_dropped']} duplicates dropped, "
          f"{ing['events_stored']} stored, chain verified={ing['hash_chain_verified']}")
    print(f"             {ing['calls_lost_in_transit']} calls lost in transit -> replayed, "
          f"reconciliation ok={ing['reconciliation_after_replay_ok']}")
    hp = r["hot_path"]
    lat = hp["gateway_latency_ms"]
    print(f"  gateway    {hp['decisions']}  p50={lat[50]}ms p95={lat[95]}ms p99={lat[99]}ms")
    print(f"  detectors  p99={r['warm_path']['detector_latency_ms'][99]}ms, "
          f"live handoffs={r['warm_path']['live_handoffs']}")
    cp = r["cold_path"]
    print(f"  audit      {cp['calls_per_second']} calls/s, second-ASR requests={cp['second_asr_requests']}, "
          f"review queue={cp['review_queue']}")
    print(f"\n  {'category':16} {'sev':8} {'pos':>5} {'recall':>7} {'95% CI':>16} {'prec':>6} {'auto-prec':>9}")
    for cat, m in r["per_category"].items():
        rec = "-" if m["recall"] is None else f"{m['recall']:.3f}"
        ci = f"[{m['recall_ci95'][0]:.3f},{m['recall_ci95'][1]:.3f}]"
        pr = "-" if m["precision_flagged"] is None else f"{m['precision_flagged']:.3f}"
        ap = "-" if m["precision_auto_confirmed"] is None else f"{m['precision_auto_confirmed']:.3f}"
        print(f"  {cat:16} {m['severity']:8} {m['positives']:>5} {rec:>7} {ci:>16} {pr:>6} {ap:>9}")
    cr = r["critical"]
    print(f"\n  critical recall {cr['detected']}/{cr['positives']} "
          f"(95% CI {cr['recall_ci95'][0]:.3f}-{cr['recall_ci95'][1]:.3f})")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="voiceguard")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="simulate traffic and run all lanes")
    r.add_argument("--calls", type=int, default=3000)
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--split", choices=["dev", "holdout"], default="holdout")
    r.add_argument("--noise", type=float, default=0.08)
    r.add_argument("--out", type=Path, default=Path("out"))
    v = sub.add_parser("verify", help="check the hash chain of an audit log")
    v.add_argument("log", type=Path)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        report = run(a.calls, a.seed, a.split, a.noise, a.out)
        _print_report(report)
        print(f"\n  report: {a.out / 'report.json'}   findings: {a.out / 'findings.jsonl'}")
        return 0
    try:
        n = verify_log(a.log)
    except IntegrityError as e:
        print(f"TAMPERED: {e}")
        return 1
    print(f"ok: {n} records, chain intact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
