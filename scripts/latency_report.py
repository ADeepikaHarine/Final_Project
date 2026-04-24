#!/usr/bin/env python3
"""
latency_report.py — Real-Time Mitigation Latency Calculator
Part of Small City Edge Security Analytics (macOS Native)

Reads shared/latency_log.json which is populated by three services:
  • simulate_attack.py  → event: "attack_start"
  • analyst.py          → event: "detection"
  • shield.py           → event: "action_taken"

Correlates events into triads (attack → detection → action) and computes:
  • Detection Latency   = detection_ms   − attack_start_ms
  • Action Latency      = action_taken_ms − detection_ms
  • Total Mitigation    = action_taken_ms − attack_start_ms

Outputs
-------
  • Formatted latency table to stdout
  • shared/latency_results.csv   — for paper plotting

Usage
-----
  # Run an attack first:
  python3 scripts/simulate_attack.py

  # Then (after ~30s for detection + response):
  python3 scripts/latency_report.py
"""

import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).parent.parent
SHARED_DIR  = ROOT / "shared"
LATENCY_LOG = SHARED_DIR / "latency_log.json"
CSV_OUT     = SHARED_DIR / "latency_results.csv"

# Maximum gap (ms) between attack_start and detection to consider them paired
PAIR_WINDOW_MS = 120_000   # 2 minutes

# ─── Colours ─────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
NC     = "\033[0m"


def load_log() -> list[dict]:
    if not LATENCY_LOG.exists():
        print(f"{RED}Error: {LATENCY_LOG} not found.{NC}")
        print("Run simulate_attack.py first to generate latency events.")
        sys.exit(1)
    try:
        data = json.loads(LATENCY_LOG.read_text())
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, IOError) as e:
        print(f"{RED}Error reading latency log: {e}{NC}")
        sys.exit(1)


def correlate_events(events: list[dict]) -> list[dict]:
    """
    Match attack_start → detection → action_taken into triads.

    Strategy: for each attack_start, find the earliest detection that follows
    it within PAIR_WINDOW_MS, then find the earliest action_taken after that
    detection. Each event is consumed at most once.
    """
    attacks   = sorted([e for e in events if e.get("event") == "attack_start"],
                        key=lambda x: x["unix_ms"])
    detections= sorted([e for e in events if e.get("event") == "detection"],
                        key=lambda x: x["unix_ms"])
    actions   = sorted([e for e in events if e.get("event") == "action_taken"],
                        key=lambda x: x["unix_ms"])

    used_det = set()
    used_act = set()
    triads   = []

    for att in attacks:
        att_ms = att["unix_ms"]

        # Find earliest unused detection after this attack
        det = None
        for i, d in enumerate(detections):
            if i in used_det:
                continue
            diff = d["unix_ms"] - att_ms
            if 0 <= diff <= PAIR_WINDOW_MS:
                det = (i, d)
                break

        # Find earliest unused action after the detection (or attack if no det)
        ref_ms = det[1]["unix_ms"] if det else att_ms
        act = None
        for j, a in enumerate(actions):
            if j in used_act:
                continue
            if a["unix_ms"] >= ref_ms:
                act = (j, a)
                break

        if det is None and act is None:
            continue   # nothing to report for this attack

        used_det.add(det[0]) if det else None
        used_act.add(act[0]) if act else None

        det_ms     = det[1]["unix_ms"]  if det else None
        act_ms_val = act[1]["unix_ms"]  if act else None

        triads.append({
            "attack_type":          att.get("attack_type", "unknown"),
            "attack_start_iso":     att["timestamp"],
            "attack_start_ms":      att_ms,
            "detection_iso":        det[1]["timestamp"]  if det else None,
            "detection_ms":         det_ms,
            "action_iso":           act[1]["timestamp"]  if act else None,
            "action_ms":            act_ms_val,
            "detection_latency_ms": (det_ms - att_ms)           if det else None,
            "action_latency_ms":    (act_ms_val - det_ms)       if (act and det) else None,
            "total_latency_ms":     (act_ms_val - att_ms)       if act else None,
            "detection_score":      det[1].get("score")         if det else None,
            "blocked_ip":           act[1].get("ip")            if act else None,
        })

    return triads


def print_report(triads: list[dict]):
    print(f"""
{BOLD}{CYAN}
╔══════════════════════════════════════════════════════════════╗
║   ⏱️   Edge Security — Real-Time Latency Report              ║
║   Attack Start → Detection → Action Taken                    ║
╚══════════════════════════════════════════════════════════════╝
{NC}""")

    if not triads:
        print(f"{YELLOW}No complete triads found in {LATENCY_LOG}{NC}")
        print("Ensure the system ran long enough for detection + response.\n")
        return

    # Summary stats
    det_lats  = [t["detection_latency_ms"] for t in triads if t["detection_latency_ms"] is not None]
    act_lats  = [t["action_latency_ms"]    for t in triads if t["action_latency_ms"]    is not None]
    tot_lats  = [t["total_latency_ms"]     for t in triads if t["total_latency_ms"]     is not None]

    def stats(vals):
        if not vals:
            return "N/A", "N/A", "N/A"
        return f"{min(vals):.0f}", f"{max(vals):.0f}", f"{sum(vals)/len(vals):.0f}"

    det_min, det_max, det_avg = stats(det_lats)
    act_min, act_max, act_avg = stats(act_lats)
    tot_min, tot_max, tot_avg = stats(tot_lats)

    print(f"{BOLD}  Summary ({len(triads)} attack events correlated):{NC}")
    print(f"  {'Phase':<30} {'Min (ms)':>9} {'Max (ms)':>9} {'Avg (ms)':>9}")
    print(f"  {'─'*60}")
    print(f"  {'Attack → Detection':<30} {det_min:>9} {det_max:>9} {det_avg:>9}")
    print(f"  {'Detection → Action':<30} {act_min:>9} {act_max:>9} {act_avg:>9}")
    print(f"  {'Total Mitigation':<30} {tot_min:>9} {tot_max:>9} {tot_avg:>9}")
    print(f"  {'─'*60}\n")

    # Per-event table
    print(f"{BOLD}  Per-Event Detail:{NC}")
    hdr = ["#", "Type", "Detect(ms)", "Action(ms)", "Total(ms)", "Blocked IP"]
    print(f"  {'─'*78}")
    print(f"  {hdr[0]:<3} {hdr[1]:<22} {hdr[2]:>10} {hdr[3]:>10} {hdr[4]:>10} {hdr[5]}")
    print(f"  {'─'*78}")
    for i, t in enumerate(triads, 1):
        dl = f"{t['detection_latency_ms']:.0f}" if t["detection_latency_ms"] is not None else "—"
        al = f"{t['action_latency_ms']:.0f}"    if t["action_latency_ms"]    is not None else "—"
        tl = f"{t['total_latency_ms']:.0f}"     if t["total_latency_ms"]     is not None else "—"
        ip = t["blocked_ip"] or "—"
        print(f"  {i:<3} {t['attack_type']:<22} {dl:>10} {al:>10} {tl:>10} {ip}")

    print(f"  {'─'*78}\n")


def write_csv(triads: list[dict]):
    fieldnames = [
        "attack_type", "attack_start_iso", "detection_iso", "action_iso",
        "detection_latency_ms", "action_latency_ms", "total_latency_ms",
        "detection_score", "blocked_ip",
    ]
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(triads)
    print(f"{GREEN}✅ Latency CSV saved → {CSV_OUT}{NC}")
    print(f"   Import this into matplotlib / R / Excel for paper figures.\n")


def main():
    events = load_log()
    print(f"Loaded {len(events)} events from {LATENCY_LOG}")

    by_type = {}
    for e in events:
        by_type.setdefault(e.get("event", "?"), 0)
        by_type[e["event"]] += 1
    for k, v in by_type.items():
        print(f"  {k:>15}: {v}")

    triads = correlate_events(events)
    print_report(triads)
    write_csv(triads)


if __name__ == "__main__":
    main()
