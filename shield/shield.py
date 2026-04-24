#!/usr/bin/env python3
"""
Shield — Automated Threat Response via eBPF/XDP + pfctl
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Reads anomalies.json produced by the Analyst service.
For any IP flagged above threshold, automatically blocks it using the
best available enforcement mechanism:

  Linux (production) : eBPF/XDP — sub-millisecond packet drop at driver level
  macOS  (dev/CI)    : pfctl    — userspace firewall (legacy fallback)

The enforcement backend is selected automatically by ebpf_shield.py.
Supports IP expiry (auto-unblock after TTL). Managed by launchd.
"""

import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Journal upgrade: unified eBPF/XDP + pfctl blocker
sys.path.insert(0, str(Path(__file__).parent))
from ebpf_shield import block_ip as _ebpf_block, unblock_ip as _ebpf_unblock, get_backend

# ─── Configuration ────────────────────────────────────────────────────────────
SHARED_DIR = Path(__file__).parent.parent / "shared"
ANOMALIES_FILE = SHARED_DIR / "anomalies.json"
BLOCK_LOG_FILE = SHARED_DIR / "block_log.json"
LATENCY_FILE   = SHARED_DIR / "latency_log.json"
LOG_FILE = "/tmp/edgesecurity-shield.log"

PF_TABLE = "edgesecurity_blacklist"
ANOMALY_THRESHOLD = 0.72    # Must match analyst threshold
BLOCK_TTL_SECONDS = 3600    # Auto-unblock after 1 hour
POLL_INTERVAL = 15          # Check every 15 seconds

# IPs that must never be blocked (localhost, multicast, etc.)
PROTECTED_IPS = {
    "127.0.0.1", "::1", "0.0.0.0",
    "255.255.255.255", "224.0.0.0", "169.254.0.0",
}

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SHIELD] %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─── Latency Event Helper ─────────────────────────────────────────────────────
import threading as _threading
_latency_lock = _threading.Lock()

def _append_latency_event(event: str, extra: dict = None):
    """Thread-safe append to shared/latency_log.json."""
    now_ms = int(time.time() * 1000)
    entry  = {
        "event":     event,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "unix_ms":   now_ms,
        **(extra or {}),
    }
    with _latency_lock:
        try:
            existing = json.loads(LATENCY_FILE.read_text()) if LATENCY_FILE.exists() else []
        except (json.JSONDecodeError, IOError):
            existing = []
        existing.append(entry)
        try:
            LATENCY_FILE.write_text(json.dumps(existing, indent=2))
        except IOError:
            pass

# ─── Block State ──────────────────────────────────────────────────────────────
# { ip: {"blocked_at": ISO, "expires_at": ISO, "reason": str} }
_block_state: dict[str, dict] = {}


def load_block_log():
    """Load existing block log from disk."""
    global _block_state
    if BLOCK_LOG_FILE.exists():
        try:
            _block_state = json.loads(BLOCK_LOG_FILE.read_text())
        except (json.JSONDecodeError, IOError):
            _block_state = {}


def save_block_log():
    """Persist current block state."""
    try:
        BLOCK_LOG_FILE.write_text(json.dumps(_block_state, indent=2))
    except IOError as e:
        log.error(f"Failed to save block log: {e}")


# ─── Enforcement Interface ─────────────────────────────────────────────────────
# Delegates to ebpf_shield.py which selects XDP (Linux) or pfctl (macOS).
# Legacy pfctl helpers below are retained for macOS install.sh compatibility.
import subprocess

def pfctl(*args) -> subprocess.CompletedProcess:
    """Raw pfctl runner — used only for table setup on macOS."""
    cmd = ["pfctl"] + list(args)
    log.debug(f"Running: {' '.join(cmd)}")
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def ensure_table_exists():
    """Make sure the pfctl table exists (macOS only — no-op on Linux/XDP)."""
    if get_backend() == "xdp_ebpf":
        log.info("[Shield] XDP backend active — pfctl table setup skipped.")
        return
    result = pfctl("-t", PF_TABLE, "-T", "show")
    if result.returncode != 0:
        log.warning(f"Table {PF_TABLE} may not exist yet. Is the anchor loaded?")
        log.warning("Run scripts/install.sh to set up the pf anchor.")


def block_ip(ip: str, reason: str = "anomaly"):
    """
    Block an IP address using the best available enforcement backend.

    Delegates to ebpf_shield.block_ip():
      Linux + XDP : BPF map write (~0.05 ms) → XDP_DROP at driver level
      macOS       : pfctl subprocess (~15–50 ms) — dev fallback
    """
    if ip in PROTECTED_IPS or ip.startswith("127.") or ip.startswith("::"):
        log.warning(f"Skipping block of protected IP: {ip}")
        return

    if ip in _block_state:
        log.debug(f"{ip} already blocked.")
        return

    success = _ebpf_block(ip, reason=reason, ttl_seconds=BLOCK_TTL_SECONDS)
    if success:
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=BLOCK_TTL_SECONDS)
        _block_state[ip] = {
            "blocked_at": now.isoformat(),
            "expires_at": expires.isoformat(),
            "reason": reason,
            "backend": get_backend(),
        }
        save_block_log()
        _append_latency_event(
            "action_taken",
            extra={"ip": ip, "reason": reason, "expires_at": expires.isoformat(),
                   "backend": get_backend()},
        )
    else:
        log.error(f"Failed to block {ip} via {get_backend()}")


def unblock_ip(ip: str, reason: str = "TTL expired"):
    """Remove an IP from the active block list via ebpf_shield."""
    _ebpf_unblock(ip, reason=reason)
    _block_state.pop(ip, None)
    save_block_log()


def get_active_blocks() -> list[str]:
    """
    Return currently tracked blocked IPs from in-memory state.
    On XDP backend, the BPF map is the authoritative source;
    _block_state mirrors it for TTL management.
    """
    return list(_block_state.keys())


# ─── Expiry Management ────────────────────────────────────────────────────────
def expire_blocks():
    """Unblock IPs whose TTL has passed."""
    now = datetime.now(timezone.utc)
    to_unblock = []
    for ip, info in _block_state.items():
        try:
            expires_at = datetime.fromisoformat(info["expires_at"])
            if now >= expires_at:
                to_unblock.append(ip)
        except (KeyError, ValueError):
            continue

    for ip in to_unblock:
        unblock_ip(ip, reason="TTL expired")


# ─── Main Response Loop ───────────────────────────────────────────────────────
def load_anomalies() -> list[dict]:
    if not ANOMALIES_FILE.exists():
        return []
    try:
        return json.loads(ANOMALIES_FILE.read_text())
    except (json.JSONDecodeError, IOError):
        return []


def process_anomalies():
    """Check latest anomaly results and block flagged IPs."""
    anomalies = load_anomalies()
    if not anomalies:
        return

    # Look at the last 3 anomaly windows
    recent = anomalies[-3:]
    for entry in recent:
        if not entry.get("is_anomaly"):
            continue
        score = entry.get("anomaly_score", 0.0)
        flagged_ips = entry.get("flagged_ips", [])
        for ip in flagged_ips:
            if ip:
                block_ip(ip, reason=f"anomaly_score={score:.2f}")


def write_status():
    """Write Shield status to shared dir for the dashboard."""
    active = get_active_blocks()
    status = {
        "service":       "shield",
        "status":        "running",
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "active_blocks": active,
        "block_count":   len(active),
        "backend":       get_backend(),
        "pf_table":      PF_TABLE,
    }
    (SHARED_DIR / "shield_status.json").write_text(json.dumps(status, indent=2))


def shutdown(signum, frame):
    log.info("Shield shutting down gracefully…")
    save_block_log()
    sys.exit(0)


def main():
    if os.geteuid() != 0:
        log.error("Shield requires root privileges for pfctl access.")
        sys.exit(1)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    load_block_log()
    ensure_table_exists()

    log.info(
        f"Shield active. Backend={get_backend().upper()} "
        f"Polling every {POLL_INTERVAL}s. TTL={BLOCK_TTL_SECONDS}s."
    )
    if get_backend() == "xdp_ebpf":
        log.info("[Shield] ⚡ XDP mode: packet drops occur at driver level (<1 ms)")
    else:
        log.info(f"[Shield] pfctl table: {PF_TABLE}")

    while True:
        try:
            expire_blocks()
            process_anomalies()
            write_status()
        except Exception as e:
            log.error(f"Shield loop error: {e}")
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
