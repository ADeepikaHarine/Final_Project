#!/usr/bin/env python3
"""
correlation_engine.py — Cross-Layer Threat Correlation Engine
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Novelty 2b: Cross-Layer Threat Correlation
==========================================
Correlates kernel-level syscall events (from ebpf_system_monitor.py) with
network-level anomaly scores (from elastic_analyst.py / analyst_advanced.py)
within a sliding 500 ms temporal window.

Trigger Rule (IMMEDIATE_CRITICAL_BLOCK):
  net_score > NET_SCORE_THRESHOLD (0.7)
  AND ≥ 1 suspicious syscall event detected within CORR_WINDOW_MS (500 ms)

On trigger: calls shield/ebpf_shield.block_ip() for every flagged IP and
appends an ablation-ready JSONL record to shared/correlation_log.jsonl.

System Integration
------------------
  Sentry (packet capture)
      │  alerts.json
      ▼
  ElasticAnalyst / AnalystAdvanced   ──pushes score──▶  CorrelationEngine
                                                                │
  eBPFSystemMonitor (kernel events)  ──pushes events──▶  CorrelationEngine
                                                                │
                                            net_score > 0.7 + syscall in window
                                                                │
                                                         ebpf_shield.block_ip()
                                                         correlation_log.jsonl

Ablation Log Schema (shared/correlation_log.jsonl)
---------------------------------------------------
Each line is a JSON object:
{
  "ts":             "ISO-8601 timestamp of the correlation decision",
  "net_score":      float  — network anomaly score [0,1],
  "net_threshold":  float  — current threshold (0.7),
  "syscall_events": list   — suspicious events in the correlation window,
  "corr_window_ms": int    — correlation window configured (500),
  "action":         str    — "IMMEDIATE_CRITICAL_BLOCK" | "NO_ACTION",
  "blocked_ips":    list   — IPs blocked in this decision,
  "tier":           str    — resource tier at decision time,
  "feature_set":    str    — "deep" | "lean",
  "latency_ms":     float  — time from score arrival to block action,
  "true_positive":  bool|null — set by evaluation harness (null = live)
}

References
----------
  - Sommer & Paxson (2010) Outside the Closed World: On Using ML for NID.
    IEEE S&P. (Multi-layer fusion rationale)
  - MITRE ATT&CK, https://attack.mitre.org/
"""

import json
import logging
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analyst"))
sys.path.insert(0, str(ROOT / "shield"))

SHARED_DIR         = ROOT / "shared"
CORR_LOG_JSONL     = SHARED_DIR / "correlation_log.jsonl"
CORR_STATUS_FILE   = SHARED_DIR / "correlation_status.json"

NET_SCORE_THRESHOLD = 0.70   # network anomaly score trigger threshold
CORR_WINDOW_MS      = 500    # milliseconds — correlation window
MAX_SCORE_HISTORY   = 100    # rolling cap on stored network score entries
EVAL_INTERVAL_S     = 1.0    # seconds between correlation evaluations


# ─── Network Anomaly Bus ──────────────────────────────────────────────────────

class NetworkAnomalyBus:
    """
    Thread-safe FIFO bus for network anomaly scores produced by the Analyst.

    Each entry: {"score": float, "flagged_ips": list[str],
                 "ts_ns": int, "tier": str, "feature_set": str}
    """

    def __init__(self, maxlen: int = MAX_SCORE_HISTORY):
        self._queue: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, score: float, flagged_ips: list,
             tier: str = "DEEP", feature_set: str = "deep",
             ts_ns: Optional[int] = None):
        entry = {
            "score":       score,
            "flagged_ips": flagged_ips,
            "tier":        tier,
            "feature_set": feature_set,
            "ts_ns":       ts_ns if ts_ns is not None else time.time_ns(),
        }
        with self._lock:
            self._queue.append(entry)

    def latest(self) -> Optional[dict]:
        """Return the most recent score entry, or None if empty."""
        with self._lock:
            return self._queue[-1] if self._queue else None

    def latest_in_window(self, window_ns: int) -> Optional[dict]:
        """
        Return the most recent entry whose ts_ns is within the last window_ns
        nanoseconds, or None.
        """
        cutoff = time.time_ns() - window_ns
        with self._lock:
            for entry in reversed(self._queue):
                if entry["ts_ns"] >= cutoff:
                    return entry
        return None


# ─── Correlation Engine ───────────────────────────────────────────────────────

class CorrelationEngine:
    """
    Evaluates the cross-layer trigger rule at EVAL_INTERVAL_S.

    Parameters
    ----------
    net_bus       : NetworkAnomalyBus — receives network anomaly scores
    syscall_monitor : eBPFSystemMonitor — provides get_recent_events()
    shield_module : module — provides block_ip() (ebpf_shield or stub)
    dry_run       : bool  — if True, logs decisions but never calls block_ip()
    """

    def __init__(self, net_bus: NetworkAnomalyBus,
                 syscall_monitor,
                 shield_module=None,
                 dry_run: bool = False):
        self._net_bus        = net_bus
        self._syscall_monitor = syscall_monitor
        self._shield         = shield_module
        self._dry_run        = dry_run
        self._stop           = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Counters for status endpoint
        self._total_evaluations   = 0
        self._total_triggers      = 0
        self._total_blocks        = 0
        self._lock = threading.Lock()

        SHARED_DIR.mkdir(parents=True, exist_ok=True)

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self):
        self._thread = threading.Thread(
            target=self._run_loop, name="CorrelationEngine", daemon=True
        )
        self._thread.start()
        log.info(
            f"[CorrelationEngine] Started — "
            f"threshold={NET_SCORE_THRESHOLD}, window={CORR_WINDOW_MS}ms, "
            f"dry_run={self._dry_run}"
        )

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)

    def evaluate_once(self) -> dict:
        """
        Run a single correlation decision. Returns the decision record.
        Can be called directly (e.g., from smoke tests) without start().
        """
        t0_ns = time.time_ns()

        # 1. Get latest network score
        net_entry = self._net_bus.latest_in_window(
            window_ns=CORR_WINDOW_MS * 1_000_000 * 4  # 4× window for recency check
        )
        net_score    = net_entry["score"]        if net_entry else 0.0
        flagged_ips  = net_entry["flagged_ips"]  if net_entry else []
        tier         = net_entry["tier"]         if net_entry else "UNKNOWN"
        feature_set  = net_entry["feature_set"]  if net_entry else "unknown"

        # 2. Get suspicious syscall events in CORR_WINDOW_MS
        since_ns      = time.time_ns() - CORR_WINDOW_MS * 1_000_000
        all_events    = self._syscall_monitor.get_recent_events(since_ns=since_ns)
        sus_events    = [e for e in all_events if e.get("suspicious")]

        # 3. Evaluate trigger rule
        net_triggered  = net_score > NET_SCORE_THRESHOLD
        kern_triggered = len(sus_events) > 0
        trigger        = net_triggered and kern_triggered

        t1_ns     = time.time_ns()
        latency_ms = (t1_ns - t0_ns) / 1_000_000.0

        action     = "IMMEDIATE_CRITICAL_BLOCK" if trigger else "NO_ACTION"
        blocked    = []

        if trigger:
            log.warning(
                f"[CorrelationEngine] 🚨 IMMEDIATE_CRITICAL_BLOCK — "
                f"net_score={net_score:.4f} (>{NET_SCORE_THRESHOLD}) "
                f"+ {len(sus_events)} suspicious syscall(s) in {CORR_WINDOW_MS}ms window"
            )
            blocked = self._execute_block(flagged_ips, sus_events, net_score)
            with self._lock:
                self._total_triggers += 1
                self._total_blocks   += len(blocked)
        else:
            level = log.debug if net_score < 0.4 else log.info
            level(
                f"[CorrelationEngine] No trigger — "
                f"net={net_score:.4f} net_trig={net_triggered} "
                f"kern_trig={kern_triggered} sus_events={len(sus_events)}"
            )

        with self._lock:
            self._total_evaluations += 1

        record = {
            "ts":             datetime.now(timezone.utc).isoformat(),
            "net_score":      round(net_score, 4),
            "net_threshold":  NET_SCORE_THRESHOLD,
            "syscall_events": [
                {k: e[k] for k in ("syscall", "comm", "pid", "path", "ts_iso")}
                for e in sus_events
            ],
            "corr_window_ms": CORR_WINDOW_MS,
            "action":         action,
            "blocked_ips":    blocked,
            "tier":           tier,
            "feature_set":    feature_set,
            "latency_ms":     round(latency_ms, 3),
            "true_positive":  None,   # filled by ablation evaluation harness
        }

        self._append_log(record)
        self._write_status(record)
        return record

    def get_status(self) -> dict:
        with self._lock:
            return {
                "service":             "correlation_engine",
                "status":              "running",
                "timestamp":           datetime.now(timezone.utc).isoformat(),
                "total_evaluations":   self._total_evaluations,
                "total_triggers":      self._total_triggers,
                "total_blocks":        self._total_blocks,
                "net_threshold":       NET_SCORE_THRESHOLD,
                "corr_window_ms":      CORR_WINDOW_MS,
                "dry_run":             self._dry_run,
            }

    # ── Internal ──────────────────────────────────────────────────────────────

    def _execute_block(self, flagged_ips: list,
                       sus_events: list, net_score: float) -> list:
        """
        Block all flagged IPs if shield is available and not in dry_run mode.
        Returns list of IPs actually blocked.
        """
        if not flagged_ips:
            log.warning(
                f"[CorrelationEngine] Trigger fired (net={net_score:.4f}) "
                f"but no flagged IPs to block — syscalls only: "
                f"{[e['syscall'] for e in sus_events]}"
            )
            return []

        blocked = []
        for ip in flagged_ips:
            if self._dry_run:
                log.info(f"[CorrelationEngine] [DRY-RUN] Would block {ip}")
                blocked.append(ip)
                continue
            if self._shield is not None:
                try:
                    success = self._shield.block_ip(
                        ip,
                        reason=f"cross_layer_correlation:net={net_score:.3f}",
                        ttl_seconds=900,   # 15-minute quarantine
                    )
                    if success:
                        log.warning(
                            f"[CorrelationEngine] ⚡ Blocked {ip} via XDP/pfctl "
                            f"(net={net_score:.3f})"
                        )
                        blocked.append(ip)
                except Exception as e:
                    log.error(f"[CorrelationEngine] block_ip({ip}) failed: {e}")
            else:
                log.warning(
                    f"[CorrelationEngine] Shield not loaded — "
                    f"would block {ip} (net={net_score:.3f})"
                )
                blocked.append(ip)
        return blocked

    def _run_loop(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self.evaluate_once()
            except Exception as e:
                log.error(f"[CorrelationEngine] Evaluation error: {e}", exc_info=True)
            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, EVAL_INTERVAL_S - elapsed))
        log.info("[CorrelationEngine] Stopped.")

    @staticmethod
    def _append_log(record: dict):
        SHARED_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with open(CORR_LOG_JSONL, "a") as f:
                f.write(json.dumps(record) + "\n")
        except IOError as e:
            log.warning(f"[CorrelationEngine] Log append failed: {e}")

    @staticmethod
    def _write_status(record: dict):
        try:
            CORR_STATUS_FILE.write_text(json.dumps(record, indent=2))
        except IOError:
            pass


# ─── Ablation Log Reader ──────────────────────────────────────────────────────

def load_correlation_log(path: Path = CORR_LOG_JSONL) -> list[dict]:
    """Load all JSONL records from the correlation log (for ablation analysis)."""
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def print_ablation_table(rows: list[dict]):
    """
    Print a formatted ablation study table from correlation log rows.
    Suitable for directly transcribing into Table IV of the paper.
    """
    triggers = [r for r in rows if r.get("action") == "IMMEDIATE_CRITICAL_BLOCK"]
    no_action = [r for r in rows if r.get("action") == "NO_ACTION"]
    lat_vals  = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    import statistics
    print("\n" + "═" * 72)
    print("  Cross-Layer Correlation — Ablation Table (Table IV)")
    print("═" * 72)
    print(f"  Total evaluations      : {len(rows)}")
    print(f"  IMMEDIATE_CRITICAL_BLOCK: {len(triggers)}")
    print(f"  NO_ACTION              : {len(no_action)}")
    print(f"  Trigger rate           : {len(triggers)/max(len(rows),1)*100:.1f}%")
    if lat_vals:
        print(f"  Latency mean (ms)      : {statistics.mean(lat_vals):.3f}")
        print(f"  Latency p95 (ms)       : {sorted(lat_vals)[int(len(lat_vals)*0.95)]:.3f}")
    if triggers:
        net_scores = [r["net_score"] for r in triggers]
        print(f"  Net score at trigger   : mean={statistics.mean(net_scores):.4f} "
              f"min={min(net_scores):.4f} max={max(net_scores):.4f}")
        tiers = [r.get("tier", "?") for r in triggers]
        from collections import Counter
        print(f"  Tier distribution      : {dict(Counter(tiers))}")
    blocked_ips_all = [ip for r in triggers for ip in r.get("blocked_ips", [])]
    print(f"  Total IPs blocked      : {len(blocked_ips_all)}")
    print("═" * 72 + "\n")


# ─── Smoke Test ───────────────────────────────────────────────────────────────

def _smoke_test():
    """
    Self-contained smoke test — no live network, no root required.
    Tests: trigger rule, no-trigger path, JSONL output, latency bounds.
    Prints ablation table summary on completion.
    """
    import tempfile

    print("\n─── CorrelationEngine Smoke Test ───\n")

    # Redirect log paths to tmp so we don't write to production shared/
    tmp = Path(tempfile.mkdtemp())
    global SHARED_DIR, CORR_LOG_JSONL, CORR_STATUS_FILE
    SHARED_DIR       = tmp
    CORR_LOG_JSONL   = tmp / "correlation_log.jsonl"
    CORR_STATUS_FILE = tmp / "correlation_status.json"

    # --- Setup: stub eBPFSystemMonitor ---
    class _StubMonitor:
        def __init__(self):
            self._events = []
        def get_recent_events(self, since_ns: int) -> list:
            return [e for e in self._events if e["ts_ns"] >= since_ns]
        def inject(self, syscall, comm="bash", path=""):
            import sys as _sys
            _sys.path.insert(0, str(ROOT / "shield"))
            from ebpf_system_monitor import make_event
            self._events.append(make_event(syscall, 9999, comm, path))

    # --- Setup: stub shield ---
    blocked_log = []
    class _StubShield:
        @staticmethod
        def block_ip(ip, reason="", ttl_seconds=0):
            blocked_log.append(ip)
            return True

    net_bus  = NetworkAnomalyBus()
    monitor  = _StubMonitor()
    engine   = CorrelationEngine(
        net_bus=net_bus,
        syscall_monitor=monitor,
        shield_module=_StubShield(),
        dry_run=False,
    )

    # Test 1: No trigger (low network score, no syscalls)
    print("Test 1: No trigger (low net_score, no syscalls)…")
    net_bus.push(score=0.3, flagged_ips=["10.0.0.1"],
                 tier="DEEP", feature_set="deep")
    r = engine.evaluate_once()
    assert r["action"] == "NO_ACTION", f"Expected NO_ACTION, got {r['action']}"
    print(f"  ✓ action={r['action']} net_score={r['net_score']}")

    # Test 2: No trigger (high net_score but no suspicious syscalls)
    print("Test 2: No trigger (high net_score but no suspicious syscalls)…")
    net_bus.push(score=0.85, flagged_ips=["10.0.0.2"],
                 tier="DEEP", feature_set="deep")
    # No syscall events injected → kern_triggered = False
    r = engine.evaluate_once()
    assert r["action"] == "NO_ACTION", f"Expected NO_ACTION, got {r['action']}"
    print(f"  ✓ action={r['action']} net_score={r['net_score']} syscalls={len(r['syscall_events'])}")

    # Test 3: IMMEDIATE_CRITICAL_BLOCK (high net_score AND suspicious syscall)
    print("Test 3: IMMEDIATE_CRITICAL_BLOCK trigger…")
    net_bus.push(score=0.91, flagged_ips=["10.0.0.5", "10.0.0.6"],
                 tier="LEAN", feature_set="lean")
    monitor.inject("execve", comm="bash",      path="/bin/sh")
    monitor.inject("memfd_create", comm="curl", path="")
    r = engine.evaluate_once()
    assert r["action"] == "IMMEDIATE_CRITICAL_BLOCK", \
        f"Expected IMMEDIATE_CRITICAL_BLOCK, got {r['action']}"
    assert len(r["blocked_ips"]) == 2, f"Expected 2 blocked IPs, got {r['blocked_ips']}"
    assert r["latency_ms"] < 100.0, f"Latency too high: {r['latency_ms']}ms"
    print(f"  ✓ action={r['action']}")
    print(f"  ✓ blocked_ips={r['blocked_ips']}")
    print(f"  ✓ syscall_events={[e['syscall'] for e in r['syscall_events']]}")
    print(f"  ✓ latency={r['latency_ms']:.3f}ms  tier={r['tier']}")

    # Test 4: openat_etc trigger
    print("Test 4: openat_etc trigger (unauthorized /etc/ write)…")
    monitor._events.clear()
    net_bus.push(score=0.78, flagged_ips=["192.168.1.50"],
                 tier="DEEP", feature_set="deep")
    monitor.inject("openat_etc", comm="python3", path="/etc/crontab")
    r = engine.evaluate_once()
    assert r["action"] == "IMMEDIATE_CRITICAL_BLOCK"
    assert any(e["syscall"] == "openat_etc" for e in r["syscall_events"])
    print(f"  ✓ action={r['action']}  /etc/ write detected")

    # Test 5: JSONL output inspection
    print("Test 5: JSONL ablation log validation…")
    rows = load_correlation_log(path=CORR_LOG_JSONL)
    assert len(rows) == 4, f"Expected 4 JSONL rows, got {len(rows)}"
    required_fields = {"ts","net_score","net_threshold","syscall_events",
                       "corr_window_ms","action","blocked_ips","tier",
                       "feature_set","latency_ms","true_positive"}
    for row in rows:
        missing = required_fields - set(row.keys())
        assert not missing, f"Missing fields: {missing}"
    print(f"  ✓ JSONL rows: {len(rows)}, all required fields present")

    # Print ablation table
    print_ablation_table(rows)

    print("✅ CorrelationEngine smoke test passed.\n")


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [CORRELATION] %(levelname)s — %(message)s"
        )
        _smoke_test()
    else:
        # Standalone: run correlation engine with live monitor
        import importlib
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [CORRELATION] %(levelname)s — %(message)s"
        )
        sys.path.insert(0, str(ROOT / "shield"))
        from shield.ebpf_system_monitor import eBPFSystemMonitor
        try:
            import shield.ebpf_shield as shield_mod
        except ImportError:
            shield_mod = None

        net_bus = NetworkAnomalyBus()
        monitor = eBPFSystemMonitor()
        monitor.start()
        engine  = CorrelationEngine(
            net_bus=net_bus,
            syscall_monitor=monitor,
            shield_module=shield_mod,
            dry_run=True,   # safe default for direct invocation
        )
        engine.start()

        print(f"\n[CorrelationEngine] Live mode — dry_run=True")
        print(f"  Net threshold  : {NET_SCORE_THRESHOLD}")
        print(f"  Window         : {CORR_WINDOW_MS}ms")
        print(f"  eBPF backend   : {monitor.backend}")
        print("  Push synthetic network scores… (Ctrl+C to stop)\n")

        import random
        rng = random.Random(42)
        try:
            while True:
                score = rng.uniform(0.0, 1.0)
                net_bus.push(score=score, flagged_ips=[f"10.0.{rng.randint(0,9)}.{rng.randint(1,254)}"],
                             tier="DEEP", feature_set="deep")
                log.info(f"Injected net_score={score:.4f}")
                time.sleep(2)
        except KeyboardInterrupt:
            pass

        engine.stop()
        monitor.stop()
        rows = load_correlation_log()
        print_ablation_table(rows)
