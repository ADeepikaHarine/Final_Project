#!/usr/bin/env python3
"""
Sentry — Network Packet Interceptor
Part of Small City Edge Security Analytics (macOS Native)

Monitors local network traffic for:
  - ARP spoofing attacks (duplicate IP->MAC mappings)
  - Suspicious outbound connections (unusual ports)

Requires root (raw socket access). Managed by launchd.
"""

import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

try:
    from scapy.all import ARP, IP, TCP, UDP, sniff, get_if_list
except ImportError:
    print("ERROR: scapy is not installed. Run: pip3 install scapy", file=sys.stderr)
    sys.exit(1)

# ─── Configuration ────────────────────────────────────────────────────────────
SHARED_DIR = Path(__file__).parent.parent / "shared"
ALERTS_FILE = SHARED_DIR / "alerts.json"
LOG_FILE = "/tmp/edgesecurity-sentry.log"
MAX_ALERTS = 500  # Keep last N alerts in file

# Ports considered "normal" for outbound traffic
ALLOWED_OUTBOUND_PORTS = {
    80, 443, 22, 53, 123, 8080, 8443, 5353,  # HTTP, HTTPS, SSH, DNS, NTP, alt HTTP, mDNS
    993, 587, 465, 25,                          # Mail
    3389, 5900,                                  # RDP, VNC
}

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SENTRY] %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─── State ────────────────────────────────────────────────────────────────────
arp_table: dict[str, str] = {}   # ip -> mac
alerts: list[dict] = []
lock = Lock()
running = True


def load_existing_alerts() -> list[dict]:
    """Load existing alerts from disk to preserve history across restarts."""
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    if ALERTS_FILE.exists():
        try:
            with open(ALERTS_FILE) as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (json.JSONDecodeError, IOError):
            return []
    return []


def flush_alerts():
    """Persist current alerts list to disk (thread-safe)."""
    with lock:
        try:
            ALERTS_FILE.write_text(json.dumps(alerts[-MAX_ALERTS:], indent=2))
        except IOError as e:
            log.error(f"Failed to write alerts: {e}")


def emit_alert(alert_type: str, severity: str, src_ip: str, detail: str, extra: dict = None):
    """Create and persist a new alert entry."""
    entry = {
        "id": int(time.time() * 1000),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": alert_type,
        "severity": severity,
        "src_ip": src_ip,
        "detail": detail,
        **(extra or {}),
    }
    with lock:
        alerts.append(entry)
    flush_alerts()
    log.warning(f"[{severity}] {alert_type} — {src_ip}: {detail}")
    return entry


# ─── ARP Spoofing Detection ───────────────────────────────────────────────────
def handle_arp(pkt):
    """Detect ARP spoofing: same IP broadcasting different MAC addresses."""
    if pkt.haslayer(ARP) and pkt[ARP].op == 2:  # ARP reply (is-at)
        src_ip = pkt[ARP].psrc
        src_mac = pkt[ARP].hwsrc

        if src_ip in arp_table:
            known_mac = arp_table[src_ip]
            if known_mac != src_mac:
                emit_alert(
                    alert_type="ARP_SPOOFING",
                    severity="CRITICAL",
                    src_ip=src_ip,
                    detail=f"MAC changed from {known_mac} to {src_mac}",
                    extra={"old_mac": known_mac, "new_mac": src_mac},
                )
        else:
            arp_table[src_ip] = src_mac
            log.debug(f"ARP learned: {src_ip} -> {src_mac}")


# ─── Suspicious Outbound Detection ───────────────────────────────────────────
def handle_ip(pkt):
    """Flag outbound connections on unusual ports."""
    if not pkt.haslayer(IP):
        return

    src_ip = pkt[IP].src
    dst_ip = pkt[IP].dst

    # Only look at outbound (skip loopback-to-loopback)
    if src_ip.startswith("127.") and dst_ip.startswith("127."):
        return

    dst_port = None
    proto = None

    if pkt.haslayer(TCP):
        dst_port = pkt[TCP].dport
        proto = "TCP"
        # Detect SYN scans (no ACK, just SYN flag)
        flags = pkt[TCP].flags
        if flags == 0x002 and dst_port not in ALLOWED_OUTBOUND_PORTS:
            emit_alert(
                alert_type="PORT_SCAN_DETECTED",
                severity="HIGH",
                src_ip=src_ip,
                detail=f"TCP SYN to {dst_ip}:{dst_port}",
                extra={"dst_ip": dst_ip, "dst_port": dst_port, "proto": proto},
            )
    elif pkt.haslayer(UDP):
        dst_port = pkt[UDP].dport
        proto = "UDP"

    if dst_port and proto and dst_port not in ALLOWED_OUTBOUND_PORTS and dst_port > 1024:
        emit_alert(
            alert_type="UNUSUAL_OUTBOUND",
            severity="MEDIUM",
            src_ip=src_ip,
            detail=f"{proto} to {dst_ip}:{dst_port}",
            extra={"dst_ip": dst_ip, "dst_port": dst_port, "proto": proto},
        )


def packet_handler(pkt):
    """Unified packet handler dispatching to specific detectors."""
    try:
        handle_arp(pkt)
        handle_ip(pkt)
    except Exception as e:
        log.debug(f"Packet handler error: {e}")


# ─── Heartbeat ───────────────────────────────────────────────────────────────
def heartbeat_loop():
    """Emit periodic heartbeat status to shared state."""
    while running:
        status = {
            "service": "sentry",
            "status": "running",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "arp_table_size": len(arp_table),
            "alert_count": len(alerts),
        }
        status_file = SHARED_DIR / "sentry_status.json"
        try:
            status_file.write_text(json.dumps(status, indent=2))
        except IOError:
            pass
        time.sleep(10)


# ─── Graceful Shutdown ────────────────────────────────────────────────────────
def shutdown(signum, frame):
    global running
    log.info("Sentry shutting down gracefully…")
    running = False
    flush_alerts()
    sys.exit(0)


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    global alerts

    if os.geteuid() != 0:
        log.error("Sentry requires root privileges for packet capture.")
        sys.exit(1)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    alerts = load_existing_alerts()
    log.info(f"Sentry starting. Loaded {len(alerts)} existing alerts.")
    log.info(f"Monitoring interfaces: {get_if_list()}")

    # Start heartbeat in background thread
    import threading
    hb = threading.Thread(target=heartbeat_loop, daemon=True)
    hb.start()

    log.info("Packet capture active. Watching for ARP spoofing and port scans…")
    sniff(
        prn=packet_handler,
        store=False,         # Don't store in memory — stream only
        filter="arp or (tcp and (tcp[tcpflags] & tcp-syn != 0)) or udp",
        stop_filter=lambda _: not running,
    )


if __name__ == "__main__":
    main()
