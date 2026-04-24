#!/usr/bin/env python3
"""
Analyst Advanced — Unsupervised ML Traffic Anomaly Detection
Part of Small City Edge Security Analytics (macOS Native)

This is a research variant of analyst.py that replaces the statistical
Z-score detector with one of two unsupervised ML models:

  - Isolation Forest  (default) — tree-based outlier detection
  - One-Class SVM     — kernel-based novelty detection

Reads  shared/alerts.json        (produced by Sentry)
Writes shared/anomalies_advanced.json
       shared/analyst_advanced_status.json

Select the active model by setting MODEL = "isolation_forest" | "ocsvm"
at the top of this file.

Managed by launchd OR run standalone:
  python3 analyst/analyst_advanced.py
"""

import json
import logging
import math
import os
import signal
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ─── Model Selection ──────────────────────────────────────────────────────────
# Set to "isolation_forest" or "ocsvm"
MODEL: str = "isolation_forest"

# ─── Configuration ────────────────────────────────────────────────────────────
SHARED_DIR     = Path(__file__).parent.parent / "shared"
ALERTS_FILE    = SHARED_DIR / "alerts.json"
ANOMALIES_FILE = SHARED_DIR / "anomalies_advanced.json"
STATUS_FILE    = SHARED_DIR / "analyst_advanced_status.json"
LOG_FILE       = "/tmp/edgesecurity-analyst-advanced.log"

WINDOW_SIZE        = 60    # seconds per analysis window
ANOMALY_THRESHOLD  = 0.60  # 0–1; ML scores tend to be more crisp than Z-score
MAX_ANOMALIES      = 200
BASELINE_MIN       = 15    # minimum windows before fitting the ML model
RETRAIN_EVERY      = 20    # re-fit every N new windows
BASELINE_MAX       = 200   # rolling cap on stored baseline vectors

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ANALYST-ADV] %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─── scikit-learn import (hard dependency for this script) ────────────────────
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.preprocessing import StandardScaler
except ImportError:
    log.error(
        "scikit-learn is not installed.\n"
        "Run: pip3 install scikit-learn\n"
        "Or:  pip3 install -r requirements-research.txt"
    )
    sys.exit(1)

# ─── Rolling baseline ─────────────────────────────────────────────────────────
_baseline_vectors: list[np.ndarray] = []   # raw (un-normalised) feature vectors
_windows_since_fit: int = 0
_model     = None   # fitted sklearn model
_scaler    = None   # fitted StandardScaler


# ─── Feature Extraction (identical to analyst.py) ────────────────────────────
def extract_features(alerts: list[dict], window_start: float, window_end: float) -> dict:
    window_alerts = []
    for a in alerts:
        try:
            ts = datetime.fromisoformat(a["timestamp"].replace("Z", "+00:00"))
            t  = ts.timestamp()
            if window_start <= t < window_end:
                window_alerts.append(a)
        except (KeyError, ValueError):
            continue

    count         = len(window_alerts)
    unique_ips    = len({a.get("src_ip", "") for a in window_alerts})
    type_counts   = Counter(a.get("type", "UNKNOWN") for a in window_alerts)
    arp_count     = type_counts.get("ARP_SPOOFING", 0)
    scan_count    = type_counts.get("PORT_SCAN_DETECTED", 0)
    outbound_count= type_counts.get("UNUSUAL_OUTBOUND", 0)

    ports = []
    for a in window_alerts:
        port = a.get("dst_port")
        if port:
            ports.append(int(port))
    port_entropy = 0.0
    if ports:
        total = len(ports)
        freq  = Counter(ports)
        port_entropy = -sum((c/total) * math.log2(c/total) for c in freq.values() if c > 0)

    crit_count    = sum(1 for a in window_alerts if a.get("severity") == "CRITICAL")
    severity_ratio= crit_count / max(count, 1)

    return {
        "alert_count":    count,
        "unique_ips":     unique_ips,
        "arp_count":      arp_count,
        "scan_count":     scan_count,
        "outbound_count": outbound_count,
        "port_entropy":   port_entropy,
        "severity_ratio": severity_ratio,
    }


def features_to_raw_vector(f: dict) -> np.ndarray:
    """Return raw (un-normalised) feature vector for ML models."""
    return np.array([
        f["alert_count"],
        f["unique_ips"],
        f["arp_count"],
        f["scan_count"],
        f["outbound_count"],
        f["port_entropy"],
        f["severity_ratio"],
    ], dtype=np.float64)


# ─── Model Training ───────────────────────────────────────────────────────────
def fit_model(baseline: list[np.ndarray]) -> tuple:
    """Fit the selected ML model on baseline (normal) windows."""
    X = np.array(baseline)
    scaler  = StandardScaler()
    X_scaled= scaler.fit_transform(X)

    if MODEL == "ocsvm":
        # nu=0.07: slightly more tolerant than default, matching benchmark_models.py.
        # Reduces live FP rate while maintaining detection sensitivity.
        clf = OneClassSVM(kernel="rbf", gamma="scale", nu=0.07)
    else:  # default: isolation_forest
        clf = IsolationForest(n_estimators=100, contamination=0.07, random_state=42)

    clf.fit(X_scaled)
    log.info(f"Fitted {MODEL} on {len(baseline)} baseline windows.")
    return clf, scaler


# ─── Scoring ──────────────────────────────────────────────────────────────────
def _sigmoid(x: float) -> float:
    """Map any real number to (0, 1)."""
    return 1.0 / (1.0 + math.exp(-x))


def score_ml(vec: np.ndarray) -> float:
    """
    Run the fitted ML model.  Returns anomaly probability in [0, 1].

    For IsolationForest:  score_samples() → raw anomaly score ∈ (−∞, 0].
      More negative = more anomalous. We negate and scale to (0, 1).

    For OneClassSVM: decision_function() → signed distance from boundary.
      Negative = anomaly. We negate and apply sigmoid.
    """
    global _model, _scaler
    if _model is None:
        return 0.0

    x_scaled = _scaler.transform(vec.reshape(1, -1))

    if MODEL == "isolation_forest":
        # score_samples returns values in (−∞, 0]; −0.5 is typical boundary
        raw = float(_model.score_samples(x_scaled)[0])
        # Negate and rescale: raw ∈ [~−1, 0] → anomaly_score ∈ [0, ~1]
        # We use sigmoid on (−raw * 10) to get a smooth 0→1 mapping
        score = _sigmoid(-raw * 8.0 - 2.0)   # tuned so that boundary ≈ 0.60
    else:  # ocsvm
        raw   = float(_model.decision_function(x_scaled)[0])
        score = _sigmoid(-raw * 3.0)

    return float(np.clip(score, 0.0, 1.0))


def compute_anomaly_score(features: dict, vec: np.ndarray) -> tuple[float, str]:
    """
    Returns (score, method_label).
    Falls back to Z-score if insufficient baseline data.
    """
    global _model, _scaler, _baseline_vectors, _windows_since_fit

    _baseline_vectors.append(vec)
    if len(_baseline_vectors) > BASELINE_MAX:
        _baseline_vectors.pop(0)

    # Retrain periodically, once we have enough data
    if len(_baseline_vectors) >= BASELINE_MIN:
        _windows_since_fit += 1
        if _model is None or _windows_since_fit >= RETRAIN_EVERY:
            _model, _scaler  = fit_model(_baseline_vectors)
            _windows_since_fit = 0

    if _model is not None:
        return score_ml(vec), MODEL
    else:
        remaining = BASELINE_MIN - len(_baseline_vectors)
        log.info(f"Building baseline ({remaining} more windows needed before fitting)…")
        return 0.0, "baseline_collecting"


# ─── IO helpers ───────────────────────────────────────────────────────────────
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


def _in_window(ts_str: str, window_start: float, window_end: float) -> bool:
    try:
        ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return window_start <= ts.timestamp() < window_end
    except (ValueError, AttributeError):
        return False


# ─── Main Analysis Loop ───────────────────────────────────────────────────────
def analyze():
    now          = time.time()
    window_start = now - WINDOW_SIZE
    alerts       = load_alerts()

    if not alerts:
        log.debug("No alerts to analyze.")
        return

    features = extract_features(alerts, window_start, now)
    vec      = features_to_raw_vector(features)
    score, method = compute_anomaly_score(features, vec)
    is_anomaly    = score >= ANOMALY_THRESHOLD

    flagged_ips = list({
        a.get("src_ip") for a in alerts
        if a.get("type") in ("ARP_SPOOFING", "PORT_SCAN_DETECTED")
        and _in_window(a.get("timestamp", ""), window_start, now)
    } - {None, ""})

    entry = {
        "id":            int(now * 1000),
        "timestamp":     datetime.now(timezone.utc).isoformat(),
        "window_seconds": WINDOW_SIZE,
        "anomaly_score": round(score, 4),
        "is_anomaly":    is_anomaly,
        "features":      features,
        "flagged_ips":   flagged_ips,
        "method":        method,
    }

    existing = load_anomalies()
    existing.append(entry)
    existing = existing[-MAX_ANOMALIES:]
    ANOMALIES_FILE.write_text(json.dumps(existing, indent=2))

    level = log.warning if is_anomaly else log.info
    level(
        f"[{method}] Score={score:.4f} {'⚠️  ANOMALY' if is_anomaly else '✅ Normal'} "
        f"alerts={features['alert_count']} scans={features['scan_count']} "
        f"IPs={features['unique_ips']} flagged={flagged_ips}"
    )

    status = {
        "service":    "analyst_advanced",
        "model":      MODEL,
        "status":     "running",
        "timestamp":  datetime.now(timezone.utc).isoformat(),
        "last_score": round(score, 4),
        "is_anomaly": is_anomaly,
        "method":     method,
        "baseline_windows": len(_baseline_vectors),
    }
    STATUS_FILE.write_text(json.dumps(status, indent=2))


# ─── Entrypoint ───────────────────────────────────────────────────────────────
def main():
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
    signal.signal(signal.SIGINT,  lambda s, f: sys.exit(0))

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    log.info(f"Analyst Advanced starting. Active model: {MODEL}")
    log.info(f"Requires {BASELINE_MIN} windows before ML model activates.")

    while True:
        try:
            analyze()
        except Exception as e:
            log.error(f"Analysis error: {e}", exc_info=True)
        time.sleep(10)


if __name__ == "__main__":
    main()
