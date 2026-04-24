#!/usr/bin/env python3
"""
simulate_attack.py — Attack Simulation for Verification
Part of Small City Edge Security Analytics (macOS Native)

Injects synthetic attack events directly into shared/alerts.json so the
Analyst and Shield services react without needing a real nmap scan.

Also shows how to run an actual nmap port scan for live testing.

Latency logging: each injection records an 'attack_start' event to
shared/latency_log.json for real-time benchmarking (Objective 2).
"""

import json
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

SHARED_DIR    = Path(__file__).parent.parent / "shared"
ALERTS_FILE   = SHARED_DIR / "alerts.json"
LATENCY_FILE  = SHARED_DIR / "latency_log.json"
_latency_lock = Lock()


# ─── Latency Logging ─────────────────────────────────────────────────────────
def append_latency_event(event: str, attack_type: str = "", extra: dict = None):
    """Append a timestamped event to shared/latency_log.json."""
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    now_ms = int(time.time() * 1000)
    entry = {
        "event":       event,
        "attack_type": attack_type,
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "unix_ms":     now_ms,
        **(extra or {}),
    }
    with _latency_lock:
        try:
            existing = json.loads(LATENCY_FILE.read_text()) if LATENCY_FILE.exists() else []
        except (json.JSONDecodeError, IOError):
            existing = []
        existing.append(entry)
        LATENCY_FILE.write_text(json.dumps(existing, indent=2))

GREEN = "\033[92m"
RED   = "\033[91m"
YELLOW = "\033[93m"
BOLD  = "\033[1m"
NC    = "\033[0m"

def banner():
    print(f"""
{BOLD}{RED}
╔══════════════════════════════════════════════════════════╗
║    🏙️  Edge Security Analytics — Attack Simulator       ║
║    Small City Security System Verification Tool          ║
╚══════════════════════════════════════════════════════════╝
{NC}""")

def load_alerts():
    if ALERTS_FILE.exists():
        try:
            return json.loads(ALERTS_FILE.read_text())
        except:
            return []
    return []

def save_alerts(alerts):
    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    ALERTS_FILE.write_text(json.dumps(alerts, indent=2))

def inject_port_scan(attacker_ip: str = "192.168.1.100", num_events: int = 25):
    """Simulate a TCP SYN port scan from a specific IP."""
    print(f"\n{YELLOW}[SIM]{NC} Injecting PORT SCAN from {attacker_ip} ({num_events} events)…")
    # Log attack_start for latency benchmarking
    append_latency_event("attack_start", attack_type="PORT_SCAN_DETECTED",
                         extra={"src_ip": attacker_ip, "num_events": num_events})

    alerts = load_alerts()
    base_time = time.time()

    for i in range(num_events):
        port = random.randint(1, 1024)
        entry = {
            "id": int((base_time + i * 0.1) * 1000),
            "timestamp": datetime.fromtimestamp(base_time + i * 0.1, tz=timezone.utc).isoformat(),
            "type": "PORT_SCAN_DETECTED",
            "severity": "HIGH",
            "src_ip": attacker_ip,
            "detail": f"TCP SYN to 127.0.0.1:{port}",
            "dst_ip": "127.0.0.1",
            "dst_port": port,
            "proto": "TCP",
        }
        alerts.append(entry)
        save_alerts(alerts)
        print(f"  {RED}→{NC} SYN to port {port:5d}", end="\r")
        time.sleep(0.05)

    print(f"\n{GREEN}✅ Injected {num_events} PORT_SCAN events from {attacker_ip}{NC}")

def inject_arp_spoof(victim_ip: str = "192.168.1.1", spoofed_mac: str = "aa:bb:cc:dd:ee:ff"):
    """Simulate an ARP spoofing event."""
    print(f"\n{YELLOW}[SIM]{NC} Injecting ARP SPOOFING on {victim_ip}…")
    # Log attack_start for latency benchmarking
    append_latency_event("attack_start", attack_type="ARP_SPOOFING",
                         extra={"victim_ip": victim_ip})

    alerts = load_alerts()
    original_mac = "11:22:33:44:55:66"

    entry = {
        "id": int(time.time() * 1000),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type": "ARP_SPOOFING",
        "severity": "CRITICAL",
        "src_ip": victim_ip,
        "detail": f"MAC changed from {original_mac} to {spoofed_mac}",
        "old_mac": original_mac,
        "new_mac": spoofed_mac,
    }
    alerts.append(entry)
    save_alerts(alerts)
    print(f"{GREEN}✅ Injected ARP_SPOOFING event on {victim_ip} (CRITICAL){NC}")

def inject_unusual_outbound(src_ip: str = "10.0.0.42", count: int = 10):
    """Simulate unusual outbound connection attempts."""
    print(f"\n{YELLOW}[SIM]{NC} Injecting UNUSUAL OUTBOUND from {src_ip}…")
    # Log attack_start for latency benchmarking
    append_latency_event("attack_start", attack_type="UNUSUAL_OUTBOUND",
                         extra={"src_ip": src_ip, "count": count})

    alerts = load_alerts()
    suspicious_ports = [4444, 6667, 9999, 31337, 1337, 12345, 54321, 8888, 7777, 6666]

    for port in suspicious_ports[:count]:
        entry = {
            "id": int(time.time() * 1000) + port,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "type": "UNUSUAL_OUTBOUND",
            "severity": "MEDIUM",
            "src_ip": src_ip,
            "detail": f"TCP to 185.220.101.{random.randint(1,255)}:{port}",
            "dst_ip": f"185.220.101.{random.randint(1,255)}",
            "dst_port": port,
            "proto": "TCP",
        }
        alerts.append(entry)
        save_alerts(alerts)
        time.sleep(0.02)

    print(f"{GREEN}✅ Injected {count} UNUSUAL_OUTBOUND events from {src_ip}{NC}")

def run_nmap_scan(target: str = "127.0.0.1"):
    """Run a real nmap SYN scan (requires nmap installed and root)."""
    print(f"\n{YELLOW}[NMAP]{NC} Running live port scan against {target}…")
    try:
        result = subprocess.run(
            ["nmap", "-sT", "-p", "1-1024", "--open", target],
            capture_output=True, text=True, timeout=60
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"{YELLOW}nmap stderr:{NC} {result.stderr}")
    except FileNotFoundError:
        print(f"{RED}nmap not found.{NC} Install with: brew install nmap")
    except subprocess.TimeoutExpired:
        print(f"{YELLOW}nmap timed out after 60s{NC}")

def show_shield_status():
    """Show current pfctl block state."""
    print(f"\n{BOLD}=== Shield Status ==={NC}")
    try:
        result = subprocess.run(
            ["pfctl", "-t", "edgesecurity_blacklist", "-T", "show"],
            capture_output=True, text=True
        )
        if result.stdout.strip():
            print(f"{RED}Blocked IPs:{NC}")
            for line in result.stdout.splitlines():
                print(f"  🚫 {line.strip()}")
        else:
            print(f"{GREEN}No IPs currently blocked.{NC}")
    except Exception as e:
        shield_status = SHARED_DIR / "shield_status.json"
        if shield_status.exists():
            s = json.loads(shield_status.read_text())
            blocks = s.get("active_blocks", [])
            if blocks:
                print(f"{RED}Blocked IPs (from shield_status.json):{NC}")
                for ip in blocks:
                    print(f"  🚫 {ip}")
            else:
                print(f"{GREEN}No IPs currently blocked.{NC}")
        else:
            print(f"{YELLOW}Shield status not available: {e}{NC}")


def main():
    banner()
    print("Choose simulation mode:")
    print("  [1] Full attack simulation (port scan + ARP spoof + unusual outbound)")
    print("  [2] Port scan only")
    print("  [3] ARP spoofing only")
    print("  [4] Run live nmap scan (requires nmap)")
    print("  [5] Show current Shield status")
    print("  [q] Quit")
    print()

    choice = input("Enter choice [1-5/q]: ").strip().lower()

    if choice == "1":
        inject_arp_spoof()
        inject_port_scan("192.168.1.100", 30)
        inject_unusual_outbound("10.0.0.42", 10)
        print(f"\n{BOLD}Attack simulation complete! Watch the dashboard at http://localhost:8080{NC}")
        print(f"{YELLOW}Shield will respond within ~15 seconds…{NC}\n")
        time.sleep(16)
        show_shield_status()
    elif choice == "2":
        inject_port_scan("192.168.1.100", 30)
    elif choice == "3":
        inject_arp_spoof()
    elif choice == "4":
        run_nmap_scan()
    elif choice == "5":
        show_shield_status()
    elif choice == "q":
        print("Exiting.")
    else:
        print(f"{RED}Unknown choice.{NC}")

if __name__ == "__main__":
    main()
