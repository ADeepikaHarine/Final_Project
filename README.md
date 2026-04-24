# 🏙️ Small City Edge Security Analytics
### macOS-Native Hub-and-Spoke Security System

A containerless, macOS-native security analytics platform using **launchd background agents**, **pfctl firewall automation**, and **AI-powered anomaly detection**.

---

## Architecture

```
[Sentry] ──alerts.json──► [Analyst] ──anomalies.json──► [Shield] ──► pfctl
                                                                        │
                                  [Dashboard @ localhost:8080] ◄─────────┘
```

| Service | Role | Runtime | launchd Agent |
|---------|------|---------|---------------|
| **Sentry** | Packet Interceptor (ARP + TCP) | Python + scapy | `com.edgesecurity.sentry` |
| **Analyst** | AI Anomaly Detector (TFLite / Z-score) | Python + numpy | `com.edgesecurity.analyst` |
| **Shield** | pfctl Firewall Manager | Python + pfctl | `com.edgesecurity.shield` |
| **Dashboard** | City Health UI | Streamlit :8080 | `com.edgesecurity.dashboard` |

---

## Quick Start

### 1. Install (requires sudo)
```bash
cd "edge-security"
sudo bash scripts/install.sh
```

This will:
- Install all Python dependencies
- Train the TFLite model (if TensorFlow available)
- Set up the pfctl anchor (`/etc/pf.anchors/edgesecurity`)
- Load all 4 launchd daemons

### 2. Open Dashboard
```bash
open http://localhost:8080
```

### 3. Simulate an Attack
```bash
python3 scripts/simulate_attack.py
```
Choose option **[1]** for a full attack simulation (port scan + ARP spoof).

### 4. Watch the Response
```bash
# See Shield blocking IPs
sudo pfctl -t edgesecurity_blacklist -T show

# Follow all logs live
tail -f /tmp/edgesecurity-*.log
```

---

## Manual Service Control

```bash
# Check all agents status
launchctl list | grep edgesecurity

# Stop a specific agent
sudo launchctl unload /Library/LaunchDaemons/com.edgesecurity.shield.plist

# Restart an agent
sudo launchctl load /Library/LaunchDaemons/com.edgesecurity.shield.plist

# Run dashboard manually (without launchd)
cd dashboard && streamlit run app.py --server.port 8080
```

---

## File Structure

```
edge-security/
├── sentry/         # Packet Interceptor (scapy)
├── analyst/        # AI Anomaly Detector (TFLite)
├── shield/         # pfctl Firewall Manager
├── dashboard/      # Streamlit Dashboard
├── shared/         # Runtime state: alerts.json, anomalies.json, block_log.json
├── launchd/        # launchd plist files
└── scripts/        # install.sh · uninstall.sh · simulate_attack.py
```

---

## Uninstall

```bash
sudo bash scripts/uninstall.sh
```

Restores `pf.conf` from backup, clears firewall table, and unloads all agents.

---

## Requirements

- macOS 12+ (Monterey or later)
- Python 3.11+
- `pip3` available
- `sudo` access (for pfctl and packet capture)
- Optional: `brew install nmap` for live scan testing
