#!/usr/bin/env python3
"""
resource_monitor.py — CPU & RAM Profiler for All 4 Edge Security Services
Part of Small City Edge Security Analytics (macOS Native)

Monitors CPU% and RSS memory (MB) of the four edge-security services
every second for a configurable duration, then writes:

  shared/resource_usage.csv     — per-second per-service readings
  shared/resource_summary.json  — min / max / avg per service

Run WHILE the simulation is active to capture realistic load figures.
Services that are not running will be reported as "not_running".

Usage
-----
  python3 scripts/resource_monitor.py              # default 60 seconds
  python3 scripts/resource_monitor.py --duration 120
  python3 scripts/resource_monitor.py --duration 30 --no-live

Dependencies
------------
  pip3 install psutil
  (or: pip3 install -r requirements-research.txt)
"""

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
SHARED_DIR = ROOT / "shared"
CSV_OUT    = SHARED_DIR / "resource_usage.csv"
JSON_OUT   = SHARED_DIR / "resource_summary.json"

# ─── Service definitions ──────────────────────────────────────────────────────
# Each entry: display name → list of substrings to match in cmdline
SERVICES = {
    "sentry":    ["sentry/sentry.py",    "sentry.py"],
    "analyst":   ["analyst/analyst.py",  "analyst.py"],
    "shield":    ["shield/shield.py",    "shield.py"],
    "dashboard": ["dashboard/",          "dashboard.py", "http.server"],
}

# ─── Colours ─────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
NC     = "\033[0m"


def check_psutil():
    try:
        import psutil
        return psutil
    except ImportError:
        print(f"{RED}psutil is not installed.{NC}")
        print("Run: pip3 install psutil")
        print("Or:  pip3 install -r requirements-research.txt")
        sys.exit(1)


def find_service_procs(psutil, services: dict) -> dict[str, list]:
    """Return {service_name: [psutil.Process, ...]} for running services."""
    found: dict[str, list] = {name: [] for name in services}

    for proc in psutil.process_iter(["pid", "name", "cmdline", "status"]):
        try:
            cmdline = " ".join(proc.info["cmdline"] or [])
            if not cmdline:
                continue
            for svc_name, keywords in services.items():
                if any(kw in cmdline for kw in keywords):
                    found[svc_name].append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return found


def sample(psutil, procs: dict[str, list]) -> dict[str, dict]:
    """Return one snapshot {service: {cpu, rss_mb, pid}}."""
    snapshot = {}
    for svc, proc_list in procs.items():
        if not proc_list:
            snapshot[svc] = {"cpu_percent": None, "rss_mb": None, "pid": None}
            continue
        # Sum across multiple PIDs (e.g. if dashboard spawns workers)
        total_cpu, total_rss = 0.0, 0.0
        pids = []
        for p in proc_list:
            try:
                cpu = p.cpu_percent(interval=None)
                mem = p.memory_info().rss / (1024 * 1024)
                total_cpu += cpu
                total_rss += mem
                pids.append(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        snapshot[svc] = {
            "cpu_percent": round(total_cpu, 2),
            "rss_mb":      round(total_rss, 2),
            "pid":         ",".join(map(str, pids)),
        }
    return snapshot


def clear_line():
    print("\033[2K\033[1A" * 7, end="", flush=True)


def print_live(snapshot: dict, elapsed: int, duration: int):
    bar_len  = 20
    bar_fill = int(bar_len * elapsed / max(duration, 1))
    bar      = "█" * bar_fill + "░" * (bar_len - bar_fill)
    pct      = int(100 * elapsed / max(duration, 1))

    print(f"\n  {CYAN}Progress:{NC} [{bar}] {pct:3d}%  ({elapsed}s / {duration}s)")
    print(f"  {'Service':<14} {'PID':<10} {'CPU %':>7} {'RAM (MB)':>9}")
    print(f"  {'─'*46}")
    for svc in SERVICES:
        s = snapshot.get(svc, {})
        pid_s = str(s.get("pid") or "—")
        if s.get("cpu_percent") is None:
            cpu_s = f"{DIM}not running{NC}"
            rss_s = ""
        else:
            cpu_s = f"{s['cpu_percent']:>7.2f}"
            rss_s = f"{s['rss_mb']:>9.1f}"
        print(f"  {svc:<14} {pid_s:<10} {cpu_s} {rss_s}")


def compute_summary(rows: list[dict]) -> dict:
    """Compute min/max/avg per service over all collected rows."""
    stats: dict[str, dict] = {}
    for svc in SERVICES:
        svc_rows = [r for r in rows if r["service"] == svc
                    and r["cpu_percent"] not in (None, "", "None")]
        if not svc_rows:
            stats[svc] = {"status": "not_running"}
            continue
        cpus = [float(r["cpu_percent"]) for r in svc_rows]
        rams = [float(r["rss_mb"])      for r in svc_rows]
        stats[svc] = {
            "status":       "monitored",
            "samples":      len(svc_rows),
            "cpu_min":      round(min(cpus), 2),
            "cpu_max":      round(max(cpus), 2),
            "cpu_avg":      round(sum(cpus) / len(cpus), 2),
            "ram_min_mb":   round(min(rams), 2),
            "ram_max_mb":   round(max(rams), 2),
            "ram_avg_mb":   round(sum(rams) / len(rams), 2),
        }
    return stats


def main():
    parser = argparse.ArgumentParser(
        description="Monitor CPU & RAM of all 4 edge-security services."
    )
    parser.add_argument(
        "--duration", "-d", type=int, default=60,
        help="Monitoring duration in seconds (default: 60)"
    )
    parser.add_argument(
        "--interval", "-i", type=float, default=1.0,
        help="Sample interval in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--no-live", action="store_true",
        help="Suppress live terminal table (only write files)"
    )
    args = parser.parse_args()

    psutil = check_psutil()
    SHARED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"""
{BOLD}{CYAN}
╔══════════════════════════════════════════════════════════════╗
║   📊  Edge Security — Resource Efficiency Monitor            ║
║   Native macOS  ·  No Docker overhead                        ║
╚══════════════════════════════════════════════════════════════╝
{NC}""")
    print(f"Duration : {args.duration}s  |  Interval : {args.interval}s")
    print(f"Output   : {CSV_OUT}")
    print(f"           {JSON_OUT}\n")

    # Discover service processes
    procs = find_service_procs(psutil, SERVICES)
    found_count = sum(1 for v in procs.values() if v)
    print(f"{YELLOW}Services found: {found_count} of {len(SERVICES)}{NC}")
    for svc, proc_list in procs.items():
        if proc_list:
            pids = [str(p.pid) for p in proc_list]
            print(f"  {GREEN}✅{NC} {svc:<14} PID(s): {', '.join(pids)}")
        else:
            print(f"  {DIM}⬜ {svc:<14} not running{NC}")

    if found_count == 0:
        print(f"\n{YELLOW}Warning: No services detected. Resource rows will show 'not_running'.{NC}")
        print("Start the services first, or run this alongside simulate_attack.py.\n")

    # Prime cpu_percent (first call always returns 0.0)
    for proc_list in procs.values():
        for p in proc_list:
            try:
                p.cpu_percent(interval=None)
            except Exception:
                pass
    time.sleep(0.5)

    rows: list[dict] = []
    start = time.time()
    elapsed = 0

    print(f"\n{BOLD}Monitoring… (Ctrl+C to stop early){NC}")
    if not args.no_live:
        # Print initial blank lines so clear_line works
        print("\n" * 7, end="")

    try:
        while elapsed < args.duration:
            loop_start   = time.time()
            ts_iso       = datetime.now(timezone.utc).isoformat()
            snapshot     = sample(psutil, procs)

            for svc, s in snapshot.items():
                rows.append({
                    "timestamp_iso": ts_iso,
                    "service":       svc,
                    "pid":           s.get("pid") or "",
                    "cpu_percent":   s.get("cpu_percent"),
                    "rss_mb":        s.get("rss_mb"),
                })

            elapsed = int(time.time() - start)

            if not args.no_live:
                clear_line()
                print_live(snapshot, elapsed, args.duration)

            # Sleep remainder of interval
            spent = time.time() - loop_start
            sleep_s = max(0.0, args.interval - spent)
            time.sleep(sleep_s)

    except KeyboardInterrupt:
        print(f"\n\n{YELLOW}Monitoring stopped early at {elapsed}s.{NC}")

    # ─── Write CSV ────────────────────────────────────────────────
    fieldnames = ["timestamp_iso", "service", "pid", "cpu_percent", "rss_mb"]
    with open(CSV_OUT, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    # ─── Write summary JSON ───────────────────────────────────────
    summary = compute_summary(rows)
    summary["meta"] = {
        "duration_s":   elapsed,
        "interval_s":   args.interval,
        "total_samples":len(rows),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note":         "Native macOS execution — no Docker container overhead",
    }
    with open(JSON_OUT, "w") as f:
        json.dump(summary, f, indent=2)

    # ─── Final summary table ──────────────────────────────────────
    print(f"\n\n{BOLD}{'─'*60}")
    print(f"  RESOURCE SUMMARY  ({elapsed}s, {len(rows)//max(len(SERVICES),1)} samples/service)")
    print(f"{'─'*60}{NC}")
    print(f"  {'Service':<14} {'CPU avg%':>9} {'CPU max%':>9} {'RAM avg MB':>11} {'RAM max MB':>11}")
    print(f"  {'─'*56}")
    for svc, s in summary.items():
        if svc == "meta":
            continue
        if s.get("status") == "not_running":
            print(f"  {svc:<14} {'(not running)':<42}")
        else:
            print(f"  {svc:<14} {s['cpu_avg']:>9.2f} {s['cpu_max']:>9.2f} "
                  f"{s['ram_avg_mb']:>11.1f} {s['ram_max_mb']:>11.1f}")

    print(f"\n{GREEN}✅ resource_usage.csv   → {CSV_OUT}{NC}")
    print(f"{GREEN}✅ resource_summary.json → {JSON_OUT}{NC}")
    print(f"\n{DIM}💡 Use these numbers to argue native vs Docker overhead in your paper.{NC}\n")


if __name__ == "__main__":
    main()
