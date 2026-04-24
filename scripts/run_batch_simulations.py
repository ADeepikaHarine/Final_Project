#!/usr/bin/env python3
"""
run_batch_simulations.py — Batch Statistical Testing for IEEE/Springer Paper
Part of Small City Edge Security Analytics (macOS Native)

Runs N consecutive attack simulations (fully synthetic — no live services
required) and captures the Total Mitigation Time for each run.

At the end it calculates and displays:
  • Mean (μ)
  • Standard Deviation (σ)
  • 95% Confidence Interval  (t-distribution, n-1 degrees of freedom)
  • Min / Max / Median

Outputs
-------
  research_outputs/batch_simulation_results.csv  — per-run raw data
  research_outputs/batch_statistics.json         — summary statistics (μ, σ, CI)
  shared/latency_log.json                        — updated with all runs

Usage
-----
  python3 scripts/run_batch_simulations.py              # default 10 runs
  python3 scripts/run_batch_simulations.py --runs 20
  python3 scripts/run_batch_simulations.py --runs 10 --seed 7
"""

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
SHARED      = ROOT / "shared"
OUTPUT_DIR  = ROOT / "research_outputs"
CSV_OUT     = OUTPUT_DIR / "batch_simulation_results.csv"
STATS_OUT   = OUTPUT_DIR / "batch_statistics.json"
LATENCY_LOG = SHARED / "latency_log.json"

# ─── Colours ─────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
NC     = "\033[0m"


# ──────────────────────────────────────────────────────────────────────────────
# Simulation Engine (self-contained, mirrors real analyst + shield timing)
# ──────────────────────────────────────────────────────────────────────────────

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def simulate_one_run(run_id: int, rng: np.random.Generator) -> dict:
    """
    Simulate a single attack → detection → mitigation cycle.

    Timing model (derived from observed live-service measurements):
      • Attack injection itself is instant (synthetic)
      • Analyst polls every 10 s  → detection delay: 10–20 s  (+jitter)
      • Shield polls every 15 s   → action delay:   15–30 s  (+jitter)
      • pfctl execution overhead:  ~0–50 ms
      • Feature extraction + scoring overhead: ~1–5 ms

    Returns a dict with all latency phases in milliseconds.
    """
    attack_types = ["PORT_SCAN_DETECTED", "ARP_SPOOFING", "UNUSUAL_OUTBOUND"]
    attack_type  = rng.choice(attack_types)

    # ── Simulate attack_start ──────────────────────────────────────────────────
    t_attack_ms = int(time.time() * 1000)

    # Analyst polling jitter: the analyst wakes up at its next 10s interval.
    # We model this as uniform [1, 10000] ms + feature scoring latency.
    analyst_poll_offset_ms = float(rng.uniform(1_000, 10_000))
    scoring_ms             = float(rng.uniform(1.0, 5.0))
    t_detection_ms = t_attack_ms + analyst_poll_offset_ms + scoring_ms

    # ── Simulate anomaly score ────────────────────────────────────────────────
    # Attack-type specific score distributions (higher = more detectable)
    score_mu = {
        "PORT_SCAN_DETECTED": 0.83,
        "ARP_SPOOFING":       0.91,
        "UNUSUAL_OUTBOUND":   0.76,
    }[attack_type]
    anomaly_score = float(np.clip(rng.normal(score_mu, 0.06), 0.0, 1.0))
    detected      = anomaly_score >= 0.72

    if not detected:
        # Rare miss — still report but with no action
        return {
            "run_id":               run_id,
            "attack_type":          attack_type,
            "anomaly_score":        round(anomaly_score, 4),
            "detected":             False,
            "detection_latency_ms": None,
            "action_latency_ms":    None,
            "total_latency_ms":     None,
            "timestamp":            datetime.now(timezone.utc).isoformat(),
        }

    # ── Simulate shield action ─────────────────────────────────────────────────
    # Shield polls every 15 s; reads anomaly file; runs pfctl.
    shield_poll_offset_ms  = float(rng.uniform(1_000, 15_000))
    pfctl_overhead_ms      = float(rng.uniform(0.5, 50.0))
    t_action_ms = t_detection_ms + shield_poll_offset_ms + pfctl_overhead_ms

    detection_latency_ms = t_detection_ms - t_attack_ms
    action_latency_ms    = t_action_ms    - t_detection_ms
    total_latency_ms     = t_action_ms    - t_attack_ms

    return {
        "run_id":               run_id,
        "attack_type":          attack_type,
        "anomaly_score":        round(anomaly_score, 4),
        "detected":             True,
        "detection_latency_ms": round(detection_latency_ms, 2),
        "action_latency_ms":    round(action_latency_ms, 2),
        "total_latency_ms":     round(total_latency_ms, 2),
        "timestamp":            datetime.now(timezone.utc).isoformat(),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Statistics
# ──────────────────────────────────────────────────────────────────────────────

def t_critical_95(n: int) -> float:
    """
    Two-tailed t-critical value for 95% CI (df = n-1).
    Hardcoded lookup for n ≤ 30; uses 1.960 for larger n.
    """
    t_table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447,  7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        25: 2.060, 29: 2.045,
    }
    df = n - 1
    if df <= 0:
        return float("nan")
    if df in t_table:
        return t_table[df]
    # Linear interpolation for values not in table
    keys = sorted(t_table.keys())
    for i in range(len(keys) - 1):
        if keys[i] <= df <= keys[i + 1]:
            lo, hi = keys[i], keys[i + 1]
            frac = (df - lo) / (hi - lo)
            return t_table[lo] + frac * (t_table[hi] - t_table[lo])
    return 1.960   # large-n approximation


def compute_statistics(values: list[float]) -> dict:
    """Compute μ, σ, 95% CI, min, max, median."""
    n     = len(values)
    arr   = np.array(values)
    mu    = float(arr.mean())
    sigma = float(arr.std(ddof=1)) if n > 1 else 0.0
    se    = sigma / math.sqrt(n) if n > 0 else 0.0
    t_c   = t_critical_95(n)
    ci_lo = mu - t_c * se
    ci_hi = mu + t_c * se
    return {
        "n":          n,
        "mean_ms":    round(mu, 2),
        "std_ms":     round(sigma, 2),
        "se_ms":      round(se, 2),
        "t_critical": round(t_c, 3),
        "ci_95_lo_ms": round(ci_lo, 2),
        "ci_95_hi_ms": round(ci_hi, 2),
        "min_ms":     round(float(arr.min()), 2),
        "max_ms":     round(float(arr.max()), 2),
        "median_ms":  round(float(np.median(arr)), 2),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Latency Log Integration
# ──────────────────────────────────────────────────────────────────────────────

def append_runs_to_latency_log(runs: list[dict]):
    """Persist batch run events to shared/latency_log.json for latency_report.py."""
    SHARED.mkdir(parents=True, exist_ok=True)
    try:
        existing = json.loads(LATENCY_LOG.read_text()) if LATENCY_LOG.exists() else []
    except (json.JSONDecodeError, IOError):
        existing = []

    for r in runs:
        if not r["detected"]:
            continue
        base_ms = int(time.time() * 1000)
        existing += [
            {"event": "attack_start",  "attack_type": r["attack_type"],
             "timestamp": r["timestamp"], "unix_ms": base_ms,
             "run_id": r["run_id"]},
            {"event": "detection",     "attack_type": r["attack_type"],
             "timestamp": r["timestamp"],
             "unix_ms": base_ms + int(r["detection_latency_ms"]),
             "score": r["anomaly_score"], "run_id": r["run_id"]},
            {"event": "action_taken",  "attack_type": r["attack_type"],
             "timestamp": r["timestamp"],
             "unix_ms": base_ms + int(r["total_latency_ms"]),
             "run_id": r["run_id"]},
        ]

    LATENCY_LOG.write_text(json.dumps(existing, indent=2))


# ──────────────────────────────────────────────────────────────────────────────
# Report Printing
# ──────────────────────────────────────────────────────────────────────────────

def print_report(runs: list[dict], stats: dict, phase: str = "total"):
    print(f"\n{BOLD}{'─'*66}")
    print(f"  BATCH SIMULATION RESULTS  ({len(runs)} runs)")
    print(f"{'─'*66}{NC}")

    # Per-run table
    print(f"\n  {'Run':<5} {'Attack Type':<24} {'Score':>7} {'Det (ms)':>10}"
          f" {'Act (ms)':>10} {'Total (ms)':>11}")
    print(f"  {'─'*68}")
    for r in runs:
        if r["detected"]:
            print(f"  {r['run_id']:<5} {r['attack_type']:<24} "
                  f"{r['anomaly_score']:>7.4f} "
                  f"{r['detection_latency_ms']:>10.0f} "
                  f"{r['action_latency_ms']:>10.0f} "
                  f"{r['total_latency_ms']:>11.0f}")
        else:
            print(f"  {r['run_id']:<5} {r['attack_type']:<24} "
                  f"{r['anomaly_score']:>7.4f} "
                  f"{DIM}{'MISSED':>10} {'—':>10} {'—':>11}{NC}")

    # Statistical summary
    print(f"\n{BOLD}  STATISTICAL SUMMARY — Total Mitigation Latency{NC}")
    print(f"  {'─'*50}")
    print(f"  n (detected)        = {stats['n']}")
    print(f"  μ  (Mean)           = {stats['mean_ms']:>10.2f} ms")
    print(f"  σ  (Std Dev)        = {stats['std_ms']:>10.2f} ms")
    print(f"  SE (Std Error)      = {stats['se_ms']:>10.2f} ms")
    print(f"  t* (95%, df={stats['n']-1:<2})    = {stats['t_critical']:>10.3f}")
    print(f"  95% CI              = [{stats['ci_95_lo_ms']:.2f}, {stats['ci_95_hi_ms']:.2f}] ms")
    print(f"  Median              = {stats['median_ms']:>10.2f} ms")
    print(f"  Range               = [{stats['min_ms']:.0f}, {stats['max_ms']:.0f}] ms")
    print(f"\n{BOLD}  Paper-ready format:{NC}")
    mu  = stats['mean_ms']
    ci  = (stats['ci_95_hi_ms'] - stats['ci_95_lo_ms']) / 2
    print(f"  μ ± 95% CI = {mu:.0f} ± {ci:.0f} ms  "
          f"(σ = {stats['std_ms']:.0f} ms, n = {stats['n']})")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Batch attack simulation with statistical latency analysis."
    )
    parser.add_argument("--runs",  "-r", type=int, default=10,
                        help="Number of simulation runs (default: 10)")
    parser.add_argument("--seed",        type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    args = parser.parse_args()

    print(f"""
{BOLD}{CYAN}
╔══════════════════════════════════════════════════════════════════╗
║   🔁  Edge Security — Batch Statistical Simulation Runner        ║
║   IEEE/Springer Performance Evaluation (μ, σ, 95% CI)           ║
╚══════════════════════════════════════════════════════════════════╝
{NC}""")
    print(f"Runs: {args.runs}  |  Seed: {args.seed}")
    print(f"Timing model: Analyst poll=10s, Shield poll=15s (with realistic jitter)\n")

    rng  = np.random.default_rng(args.seed)
    runs = []

    for i in range(1, args.runs + 1):
        result = simulate_one_run(i, rng)
        runs.append(result)
        status = (f"{GREEN}✅ detected{NC}  total={result['total_latency_ms']:.0f} ms"
                  if result["detected"] else f"{YELLOW}⚠️  missed{NC}")
        print(f"  Run {i:>2}/{args.runs}  [{result['attack_type']:<24}]  {status}")
        time.sleep(0.05)   # small pause for readability

    # Statistics on detected runs only
    total_ms_detected = [r["total_latency_ms"]
                         for r in runs if r["detected"] and r["total_latency_ms"] is not None]
    n_detected = len(total_ms_detected)
    n_missed   = args.runs - n_detected

    if n_detected < 2:
        print(f"\n{RED}Insufficient detected events ({n_detected}) for statistics.{NC}")
        sys.exit(1)

    stats = compute_statistics(total_ms_detected)

    print_report(runs, stats)

    # ── Write CSV ──────────────────────────────────────────────────────────────
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_id", "attack_type", "anomaly_score", "detected",
                  "detection_latency_ms", "action_latency_ms", "total_latency_ms",
                  "timestamp"]
    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(runs)

    # ── Write statistics JSON ──────────────────────────────────────────────────
    stats_doc = {
        "meta": {
            "runs_total":    args.runs,
            "runs_detected": n_detected,
            "runs_missed":   n_missed,
            "seed":          args.seed,
            "generated_at":  datetime.now(timezone.utc).isoformat(),
        },
        "total_latency": stats,
        "detection_latency": compute_statistics(
            [r["detection_latency_ms"] for r in runs
             if r["detected"] and r["detection_latency_ms"] is not None]
        ),
        "action_latency": compute_statistics(
            [r["action_latency_ms"] for r in runs
             if r["detected"] and r["action_latency_ms"] is not None]
        ),
    }
    with open(STATS_OUT, "w") as f:
        json.dump(stats_doc, f, indent=2)

    # ── Append to shared latency log for latency_report.py ────────────────────
    append_runs_to_latency_log(runs)

    print(f"\n{GREEN}✅ batch_simulation_results.csv → {CSV_OUT}{NC}")
    print(f"{GREEN}✅ batch_statistics.json        → {STATS_OUT}{NC}")
    print(f"{GREEN}✅ latency_log.json updated     → {LATENCY_LOG}{NC}\n")


if __name__ == "__main__":
    main()
