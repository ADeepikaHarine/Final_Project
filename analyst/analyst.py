#!/usr/bin/env python3
"""
Analyst — Adaptive Anomaly Detection with Concept-Drift Awareness
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Reads alerts.json from Sentry, extracts time-series features, and scores
traffic windows using an Adaptive Online One-Class SVM (AdaptiveOCSVM) that:
  - Maintains a bounded sliding-window feature buffer (W=200, ≈ 5 KB)
  - Detects concept drift via the Page-Hinkley Test (PHT)
  - Automatically retrains when drift is confirmed or every 50 windows
  - Shares model weights (not raw data) with a Federated Learning aggregator
    every FL_SYNC_INTERVAL seconds (default: 300 s)

Writes anomaly scores + drift flags to shared/anomalies.json.
Managed by launchd with StartInterval=10.

Journal upgrade targets:
  Recall ≥ 0.94  |  Drift recovery < 50 samples  |  RSS < 80 MB
"""

import json
import logging
import math
import os
import signal
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ─── Journal Upgrade Imports ──────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))  # ensure local imports resolve
from adaptive_ocsvm import AdaptiveOCSVM
import fl_client

# ─── Configuration ────────────────────────────────────────────────────────────
SHARED_DIR = Path(__file__).parent.parent / "shared"
ALERTS_FILE = SHARED_DIR / "alerts.json"
ANOMALIES_FILE = SHARED_DIR / "anomalies.json"
MODEL_PATH = Path(__file__).parent / "model" / "traffic_model.tflite"
LATENCY_FILE = SHARED_DIR / "latency_log.json"
LOG_FILE = "/tmp/edgesecurity-analyst.log"

WINDOW_SIZE = 60          # seconds per analysis window
ANOMALY_THRESHOLD = 0.50  # adaptive model: 0.5 = decision boundary
MAX_ANOMALIES = 200
DRIFT_LOG_FILE = SHARED_DIR / "drift_log.json"

# Federated Learning sync interval (seconds); set FL_ENABLED=false to disable
FL_SYNC_INTERVAL = int(os.environ.get("FL_SYNC_INTERVAL", "300"))

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ANALYST] %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─── Latency Event Helper ─────────────────────────────────────────────────────
_latency_lock = __import__("threading").Lock()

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

# ─── Adaptive OC-SVM Model ────────────────────────────────────────────────────
# Replaces static Z-score + TFLite with a drift-aware adaptive model.
# Memory: < 1 MB (bounded by sliding window W=200 and max ~100 support vectors).
_adaptive_model = AdaptiveOCSVM(
    window_size=200,
    min_train_size=30,
    nu=float(os.environ.get("OCSVM_NU", "0.05")),   # FPR bound; tune for Recall
    kernel="rbf",
    retrain_interval=50,
    pht_delta=0.005,
    pht_lambda=50.0,
)
_last_fl_sync: float = 0.0

def load_model():
    """Initialise the adaptive model (no file load required for OC-SVM)."""
    log.info(
        f"AdaptiveOCSVM initialised "
        f"(nu={_adaptive_model.nu}, W={_adaptive_model.window_size}, "
        f"retrain_interval={_adaptive_model.retrain_interval})"
    )
    # Attempt to pull any pre-existing FL global weights on startup
    if fl_client.aggregator_reachable():
        fl_client.pull_and_apply_weights(_adaptive_model)
    return True


# ─── Feature Extraction ───────────────────────────────────────────────────────
def extract_features(alerts: list[dict], window_start: float, window_end: float) -> dict:
    """Extract numeric features from a time window of alerts."""
    window_alerts = []
    for a in alerts:
        try:
            ts = datetime.fromisoformat(a["timestamp"].replace("Z", "+00:00"))
            t = ts.timestamp()
            if window_start <= t < window_end:
                window_alerts.append(a)
        except (KeyError, ValueError):
            continue

    count = len(window_alerts)
    unique_ips = len({a.get("src_ip", "") for a in window_alerts})
    type_counts = Counter(a.get("type", "UNKNOWN") for a in window_alerts)
    arp_count = type_counts.get("ARP_SPOOFING", 0)
    scan_count = type_counts.get("PORT_SCAN_DETECTED", 0)
    outbound_count = type_counts.get("UNUSUAL_OUTBOUND", 0)

    # Port entropy: measure diversity of destination ports
    ports = []
    for a in window_alerts:
        port = a.get("dst_port")
        if port:
            ports.append(int(port))
    port_entropy = 0.0
    if ports:
        total = len(ports)
        freq = Counter(ports)
        port_entropy = -sum((c / total) * math.log2(c / total) for c in freq.values() if c > 0)

    # Critical-severity ratio
    crit_count = sum(1 for a in window_alerts if a.get("severity") == "CRITICAL")
    severity_ratio = crit_count / max(count, 1)

    return {
        "alert_count": count,
        "unique_ips": unique_ips,
        "arp_count": arp_count,
        "scan_count": scan_count,
        "outbound_count": outbound_count,
        "port_entropy": port_entropy,
        "severity_ratio": severity_ratio,
    }


def features_to_vector(f: dict) -> np.ndarray:
    """Convert feature dict to normalized numpy vector."""
    return np.array([
        min(f["alert_count"] / 50.0, 1.0),
        min(f["unique_ips"] / 20.0, 1.0),
        min(f["arp_count"] / 5.0, 1.0),
        min(f["scan_count"] / 10.0, 1.0),
        min(f["outbound_count"] / 30.0, 1.0),
        min(f["port_entropy"] / 8.0, 1.0),
        f["severity_ratio"],
    ], dtype=np.float32)


# ─── Scoring (Adaptive OC-SVM) ────────────────────────────────────────────────

def compute_anomaly_score(features: dict) -> tuple[float, bool]:
    """
    Score a feature dict using the adaptive OC-SVM.

    Returns
    -------
    score         : float ∈ [0, 1] — 0 = normal, 1 = highly anomalous
    drift_detected: bool  — True if PHT fired (concept drift confirmed)
    """
    vec = features_to_vector(features)
    return _adaptive_model.score(vec)


def _append_drift_event(score: float, flagged_ips: list, drift_count: int):
    """Log drift detection event to shared/drift_log.json for dashboard."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "score": round(score, 4),
        "flagged_ips": flagged_ips,
        "model_drift_count": drift_count,
    }
    try:
        existing = json.loads(DRIFT_LOG_FILE.read_text()) if DRIFT_LOG_FILE.exists() else []
    except (json.JSONDecodeError, IOError):
        existing = []
    existing.append(entry)
    existing = existing[-200:]   # cap log size
    DRIFT_LOG_FILE.write_text(json.dumps(existing, indent=2))


# ─── Main Analysis Loop ───────────────────────────────────────────────────────
def load_alerts() -> list[dict]:
    if not ALERTS_FILE.exists():
        return []
    try:
        return json.loads(ALERTS_FILE.read_text())
    except (json.JSONDecodeError, IOError):
        return []


def load_anomalies() -> list[dict]:
    if not ANOMALIES_FILE.exists():
        return []
    try:
        return json.loads(ANOMALIES_FILE.read_text())
    except (json.JSONDecodeError, IOError):
        return []


def analyze():
    """Run one analysis pass over the alert window."""
    global _last_fl_sync
    now = time.time()
    window_start = now - WINDOW_SIZE
    alerts = load_alerts()

    if not alerts:
        log.debug("No alerts to analyze.")
        return

    features = extract_features(alerts, window_start, now)
    score, drift_detected = compute_anomaly_score(features)
    is_anomaly = score >= ANOMALY_THRESHOLD

    # Collect flagged IPs (from scan + ARP alerts in window)
    flagged_ips = list({
        a.get("src_ip") for a in alerts
        if a.get("type") in ("ARP_SPOOFING", "PORT_SCAN_DETECTED")
        and _in_window(a.get("timestamp", ""), window_start, now)
    } - {None, ""})

    model_status = _adaptive_model.get_status()

    entry = {
        "id": int(now * 1000),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "window_seconds": WINDOW_SIZE,
        "anomaly_score": round(score, 4),
        "is_anomaly": is_anomaly,
        "features": features,
        "flagged_ips": flagged_ips,
        "method": "adaptive_ocsvm",
        "drift_detected": drift_detected,
        "model_retrains": model_status["retrain_count"],
        "model_drift_count": model_status["drift_count"],
    }

    existing = load_anomalies()
    existing.append(entry)
    existing = existing[-MAX_ANOMALIES:]
    ANOMALIES_FILE.write_text(json.dumps(existing, indent=2))

    level = log.warning if is_anomaly else log.info
    drift_marker = " 🔀 DRIFT" if drift_detected else ""
    level(
        f"Score={score:.4f} {'⚠️  ANOMALY' if is_anomaly else '✅ Normal'}{drift_marker} "
        f"alerts={features['alert_count']} scans={features['scan_count']} "
        f"IPs={features['unique_ips']} flagged={flagged_ips} "
        f"retrains={model_status['retrain_count']}"
    )

    # Log drift events separately for dashboard
    if drift_detected:
        _append_drift_event(score, flagged_ips, model_status["drift_count"])

    # Log detection timestamp for latency benchmarking
    if is_anomaly:
        _append_latency_event(
            "detection",
            extra={
                "score":        round(score, 4),
                "flagged_ips":  flagged_ips,
                "method":       "adaptive_ocsvm",
                "drift":        drift_detected,
            },
        )

    # ── Periodic FL sync ──────────────────────────────────────────────────────
    if now - _last_fl_sync >= FL_SYNC_INTERVAL:
        if fl_client.aggregator_reachable():
            sync_result = fl_client.sync_round(_adaptive_model)
            log.info(
                f"[FL] Sync round: pushed={sync_result['pushed']} "
                f"pulled={sync_result['pulled']} "
                f"latency={sync_result['round_latency_ms']:.1f}ms"
            )
        _last_fl_sync = now

    # Write status heartbeat
    status = {
        "service": "analyst",
        "status": "running",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "last_score": round(score, 4),
        "is_anomaly": is_anomaly,
        "method": "adaptive_ocsvm",
        "drift_detected": drift_detected,
        "model": model_status,
    }
    (SHARED_DIR / "analyst_status.json").write_text(json.dumps(status, indent=2))


def _in_window(ts_str: str, window_start: float, window_end: float) -> bool:
    try:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        t = ts.timestamp()
        return window_start <= t < window_end
    except (ValueError, AttributeError):
        return False


# ─── Entrypoint ───────────────────────────────────────────────────────────────
def main():
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
    signal.signal(signal.SIGINT, lambda s, f: sys.exit(0))

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    load_model()

    log.info("Analyst starting continuous analysis loop…")
    while True:
        try:
            analyze()
        except Exception as e:
            log.error(f"Analysis error: {e}")
        time.sleep(10)


if __name__ == "__main__":
    main()
