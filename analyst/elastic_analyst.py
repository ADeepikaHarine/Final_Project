#!/usr/bin/env python3
"""
elastic_analyst.py — Resource-Elastic OC-SVM Analyst Engine
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Novelty 1: Resource-Elastic OC-SVM Engine
==========================================
Implements a dynamic controller that monitors system resources (CPU load,
battery level, and thermal state) and automatically switches between a
"Deep Feature Set" (15 features) and a "Lean Feature Set" (top 5 by mutual
information rank) to maintain <150 MB RSS while preserving detection quality.

Key Algorithmic Contributions
------------------------------
1. ResourceMonitor  — polls psutil every RESOURCE_POLL_S seconds; classifies
                       the current state as LEAN or DEEP tier.
2. ElasticFeatureSelector — extracts 15 or 5 features depending on tier.
3. Adaptive PHT Thresholding — uses tighter (λ=30, δ=0.01) parameters in
   the LEAN tier to compensate for reduced feature discriminability, thereby
   maintaining high Recall during resource-constrained bursts.
4. Tier-aware logging — every analysis window appends one JSONL row to
   shared/elastic_log.jsonl enabling a direct ablation comparison between
   Lean and Deep execution paths.

Memory Budget (at W=200, 15-feature DEEP mode, sklearn OC-SVM, RBF kernel):
  Feature buffer  : 200 × 15 × 4 bytes  ≈  12.0 KB
  Support vectors : 100 × 15 × 8 bytes  ≈  12.0 KB
  sklearn overhead:                      ≈  500  KB
  ResourceMonitor background thread:     ≈  200  KB
  TOTAL                                  < 1.5 MB  ✅ (within 150 MB budget)

References
----------
  - Schölkopf et al. (2001) Estimating the support of a high-dimensional
    distribution. Neural Computation 13(7).
  - Page (1954) Continuous inspection schemes. Biometrika 41(1/2).
  - Gama et al. (2014) A survey on concept drift adaptation. ACM CSUR 46(4).
  - Chandola et al. (2009) Anomaly detection: A survey. ACM CSUR 41(3).
"""

import json
import logging
import math
import os
import signal
import sys
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np

# ─── Path setup ───────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
SHARED_DIR = ROOT / "shared"
ALERTS_FILE    = SHARED_DIR / "alerts.json"
STATUS_FILE    = SHARED_DIR / "elastic_status.json"
LOG_JSONL      = SHARED_DIR / "elastic_log.jsonl"
LOG_FILE       = "/tmp/edgesecurity-elastic-analyst.log"

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [ELASTIC-ANALYST] %(levelname)s — %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ─── Resource Tier Thresholds ─────────────────────────────────────────────────
CPU_LEAN_THRESHOLD     = 70.0   # % — switch to LEAN above this CPU load
BATTERY_LEAN_THRESHOLD = 20.0   # % — switch to LEAN below this charge level
THERMAL_LEAN_THRESHOLD = 85.0   # °C — switch to LEAN above this temperature
RESOURCE_POLL_S        = 2.0    # seconds between psutil polls

# ─── Analysis Loop ────────────────────────────────────────────────────────────
WINDOW_SIZE       = 60     # seconds per analysis window
ANOMALY_THRESHOLD = 0.60   # anomaly score decision boundary
MAX_ANOMALIES     = 200    # cap on stored anomaly records

# ─── Adaptive PHT Parameters per Resource Tier ────────────────────────────────
# LEAN tier uses tighter parameters to compensate for reduced feature
# discriminability — lower λ triggers retraining sooner after drift,
# maintaining Recall despite coarser feature representation.
PHT_PARAMS = {
    "DEEP": {"delta": 0.005, "lambda_": 50.0, "retrain_interval": 50},
    "LEAN": {"delta": 0.010, "lambda_": 30.0, "retrain_interval": 30},
}


# ─── Resource Monitor ─────────────────────────────────────────────────────────

class ResourceMonitor:
    """
    Background thread that classifies system state as LEAN or DEEP resource tier.

    Tier selection (evaluated in priority order):
      LEAN  →  CPU load  > CPU_LEAN_THRESHOLD   (70 %)
          OR   battery   ≤ BATTERY_LEAN_THRESHOLD (20 %)
          OR   thermal   > THERMAL_LEAN_THRESHOLD (85 °C)
      DEEP  →  all other states (default / charged / cool)

    Thread-safe reads via current_tier property and current_metrics property.
    """

    def __init__(self):
        self._tier: str = "DEEP"
        self._cpu: float = 0.0
        self._battery_pct: Optional[float] = None
        self._thermal_c: Optional[float] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()

    def _poll(self):
        try:
            import psutil
        except ImportError:
            log.warning("[ResourceMonitor] psutil not installed — defaulting to DEEP tier.")
            return

        # Prime CPU percent (first call always returns 0.0)
        psutil.cpu_percent(interval=None)
        time.sleep(0.1)

        while not self._stop.is_set():
            t0 = time.monotonic()

            cpu    = psutil.cpu_percent(interval=None)
            batt   = psutil.sensors_battery()
            batt_pct = batt.percent if batt is not None else None

            # Aggregate all thermal sensors; take the maximum reading
            thermal_c = None
            try:
                temps = psutil.sensors_temperatures()
                all_readings = [
                    r.current
                    for readings in temps.values()
                    for r in readings
                ]
                if all_readings:
                    thermal_c = max(all_readings)
            except (AttributeError, OSError):
                pass  # sensors_temperatures() unavailable on macOS

            # Determine tier
            lean_reasons = []
            if cpu > CPU_LEAN_THRESHOLD:
                lean_reasons.append(f"cpu={cpu:.1f}%")
            if batt_pct is not None and batt_pct <= BATTERY_LEAN_THRESHOLD:
                lean_reasons.append(f"battery={batt_pct:.1f}%")
            if thermal_c is not None and thermal_c > THERMAL_LEAN_THRESHOLD:
                lean_reasons.append(f"thermal={thermal_c:.1f}°C")

            tier = "LEAN" if lean_reasons else "DEEP"

            with self._lock:
                prev = self._tier
                self._tier       = tier
                self._cpu        = cpu
                self._battery_pct = batt_pct
                self._thermal_c  = thermal_c

            if tier != prev:
                log.warning(
                    f"[ResourceMonitor] Tier switch: {prev} → {tier}  "
                    f"(reason: {', '.join(lean_reasons) or 'restored'})"
                )

            elapsed = time.monotonic() - t0
            self._stop.wait(max(0.0, RESOURCE_POLL_S - elapsed))

    def start(self):
        t = threading.Thread(target=self._poll, name="ResourceMonitor", daemon=True)
        t.start()

    def stop(self):
        self._stop.set()

    @property
    def current_tier(self) -> str:
        with self._lock:
            return self._tier

    @property
    def current_metrics(self) -> dict:
        with self._lock:
            return {
                "tier":        self._tier,
                "cpu_pct":     round(self._cpu, 1),
                "battery_pct": self._battery_pct,
                "thermal_c":   self._thermal_c,
            }


# ─── Feature Definitions ──────────────────────────────────────────────────────

# LEAN: top-5 features by mutual information rank (estimated on synthetic CIC-IDS
# traffic; see benchmark_models.py for MI computation).
LEAN_FEATURES = [
    "alert_count",
    "scan_count",
    "arp_count",
    "port_entropy",
    "severity_ratio",
]

# DEEP: the 7 original features PLUS 8 derived behavioural features.
DEEP_FEATURES = LEAN_FEATURES + [
    "unique_ips",
    "outbound_count",
    "unique_dst_ports",
    "tcp_syn_ratio",
    "udp_fraction",
    "critical_alert_rate",
    "burst_coefficient",
    "inter_alert_jitter",
    "dst_ip_diversity",
    "protocol_entropy",
]
# 5 + 10 = 15 deep features total


class ElasticFeatureSelector:
    """
    Extracts either the 15-feature DEEP vector or the 5-feature LEAN vector
    from a window of raw alert dicts.

    The DEEP features are a strict superset of the LEAN features, so the
    OC-SVM model is retrained whenever the feature dimension changes.
    """

    @staticmethod
    def extract(alerts: list[dict],
                window_start: float,
                window_end: float,
                tier: str) -> tuple[np.ndarray, dict]:
        """
        Returns (feature_vector, feature_dict) for the given tier.
        """
        window_alerts = []
        for a in alerts:
            try:
                ts = datetime.fromisoformat(a["timestamp"].replace("Z", "+00:00"))
                if window_start <= ts.timestamp() < window_end:
                    window_alerts.append(a)
            except (KeyError, ValueError):
                continue

        count       = len(window_alerts)
        type_counts = Counter(a.get("type", "UNKNOWN") for a in window_alerts)
        ports       = [int(a["dst_port"]) for a in window_alerts if a.get("dst_port")]
        protos      = [a.get("proto", "unknown") for a in window_alerts]
        dst_ips     = [a.get("dst_ip", "") for a in window_alerts]

        # ── LEAN features (shared base) ───────────────────────────────────────
        port_entropy = _entropy(Counter(ports)) if ports else 0.0
        crit_count   = sum(1 for a in window_alerts if a.get("severity") == "CRITICAL")
        arp_count    = type_counts.get("ARP_SPOOFING", 0)
        scan_count   = type_counts.get("PORT_SCAN_DETECTED", 0)
        feat = {
            "alert_count":   count,
            "scan_count":    scan_count,
            "arp_count":     arp_count,
            "port_entropy":  round(port_entropy, 4),
            "severity_ratio": round(crit_count / max(count, 1), 4),
        }

        if tier == "LEAN":
            vec = np.array([feat[k] for k in LEAN_FEATURES], dtype=np.float32)
            return vec, feat

        # ── DEEP features (additional 10) ────────────────────────────────────
        unique_ips      = len({a.get("src_ip", "") for a in window_alerts} - {""})
        outbound_count  = type_counts.get("UNUSUAL_OUTBOUND", 0)
        unique_dst_ports= len(set(ports))

        tcp_alerts = [a for a in window_alerts if a.get("proto", "").upper() == "TCP"]
        syn_alerts = [a for a in tcp_alerts if a.get("flags") == "S"]
        tcp_syn_ratio = len(syn_alerts) / max(len(tcp_alerts), 1)

        udp_count     = sum(1 for p in protos if p.upper() == "UDP")
        udp_fraction  = udp_count / max(count, 1)

        critical_alert_rate = crit_count / max(WINDOW_SIZE, 1)   # per second

        # Burst coefficient: ratio of max alerts in any 10-s sub-window to mean
        if count > 0:
            ts_list = sorted([
                datetime.fromisoformat(a["timestamp"].replace("Z", "+00:00")).timestamp()
                for a in window_alerts
                if a.get("timestamp")
            ])
            sub_bins = np.histogram(ts_list, bins=max(1, WINDOW_SIZE // 10),
                                    range=(window_start, window_end))[0]
            mean_bin = sub_bins.mean() or 1.0
            burst_coefficient = float(sub_bins.max()) / mean_bin
        else:
            burst_coefficient = 1.0

        # Inter-alert jitter (coefficient of variation of inter-arrival times)
        if len(ts_list if count > 0 else []) > 1:
            iats = np.diff(sorted(ts_list))
            inter_alert_jitter = float(iats.std() / max(iats.mean(), 1e-9))
        else:
            inter_alert_jitter = 0.0

        dst_ip_diversity   = len(set(dst_ips) - {""}) / max(count, 1)
        protocol_entropy   = _entropy(Counter(p.upper() for p in protos)) if protos else 0.0

        deep_extra = {
            "unique_ips":          unique_ips,
            "outbound_count":      outbound_count,
            "unique_dst_ports":    unique_dst_ports,
            "tcp_syn_ratio":       round(tcp_syn_ratio, 4),
            "udp_fraction":        round(udp_fraction, 4),
            "critical_alert_rate": round(critical_alert_rate, 4),
            "burst_coefficient":   round(burst_coefficient, 4),
            "inter_alert_jitter":  round(inter_alert_jitter, 4),
            "dst_ip_diversity":    round(dst_ip_diversity, 4),
            "protocol_entropy":    round(protocol_entropy, 4),
        }
        feat.update(deep_extra)
        vec = np.array([feat[k] for k in DEEP_FEATURES], dtype=np.float32)
        return vec, feat


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if not total:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counter.values() if c > 0)


# ─── Elastic Analyst (main class) ─────────────────────────────────────────────

class ElasticAnalyst:
    """
    Wraps AdaptiveOCSVM with resource-aware feature elasticity.

    On each call to analyze():
      1. ResourceMonitor determines the current tier (LEAN or DEEP).
      2. ElasticFeatureSelector extracts the appropriate feature vector.
      3. If the tier has changed since the last call, the OC-SVM model is
         rebuilt with the new feature dimension and reconfigured PHT params.
      4. score() is called on the (possibly re-dimensioned) AdaptiveOCSVM.
      5. Telemetry is written to shared/elastic_status.json and
         shared/elastic_log.jsonl for ablation study consumption.
    """

    def __init__(self):
        sys.path.insert(0, str(ROOT / "analyst"))
        from adaptive_ocsvm import AdaptiveOCSVM  # local import to keep path clean

        self._AdaptiveOCSVM = AdaptiveOCSVM
        self._resource_monitor = ResourceMonitor()
        self._current_tier: str = "DEEP"
        self._model = self._build_model("DEEP")
        self._selector = ElasticFeatureSelector()
        self._lock = threading.Lock()
        self._analysis_count = 0
        self._tier_switches = 0

    def _build_model(self, tier: str):
        p = PHT_PARAMS[tier]
        return self._AdaptiveOCSVM(
            window_size=200,
            min_train_size=30,
            nu=0.05,
            kernel="rbf",
            retrain_interval=p["retrain_interval"],
            pht_delta=p["delta"],
            pht_lambda=p["lambda_"],
        )

    def start(self):
        self._resource_monitor.start()
        log.info("[ElasticAnalyst] ResourceMonitor started.")

    def stop(self):
        self._resource_monitor.stop()

    def analyze(self, alerts: list[dict]) -> dict:
        """
        Run one analysis window. Returns a telemetry dict.
        Called once per WINDOW_SIZE cycle by the main loop.
        """
        now          = time.time()
        window_start = now - WINDOW_SIZE
        tier         = self._resource_monitor.current_tier
        res_metrics  = self._resource_monitor.current_metrics

        vec, feat = ElasticFeatureSelector.extract(
            alerts, window_start, now, tier
        )

        with self._lock:
            # Rebuild model if feature dimension changed (tier switch)
            if tier != self._current_tier:
                self._tier_switches += 1
                log.warning(
                    f"[ElasticAnalyst] Feature set switching: "
                    f"{self._current_tier}({len(DEEP_FEATURES if self._current_tier=='DEEP' else LEAN_FEATURES)}d)"
                    f" → {tier}({len(vec)}d)  "
                    f"[switch #{self._tier_switches}]"
                )
                self._model = self._build_model(tier)
                self._current_tier = tier

            score, drift = self._model.score(vec)
            is_anomaly   = score >= ANOMALY_THRESHOLD
            model_status = self._model.get_status()
            self._analysis_count += 1

        pht_cfg   = PHT_PARAMS[tier]
        entry = {
            "ts":              datetime.now(timezone.utc).isoformat(),
            "window_s":        WINDOW_SIZE,
            "tier":            tier,
            "feature_set":     "deep" if tier == "DEEP" else "lean",
            "n_features":      len(vec),
            "anomaly_score":   round(float(score), 4),
            "is_anomaly":      is_anomaly,
            "drift_detected":  drift,
            "pht_delta":       pht_cfg["delta"],
            "pht_lambda":      pht_cfg["lambda_"],
            "retrain_interval":pht_cfg["retrain_interval"],
            "features":        feat,
            "model_status":    model_status,
            "resource":        res_metrics,
            "tier_switches":   self._tier_switches,
            "analysis_count":  self._analysis_count,
        }

        self._write_status(entry)
        self._append_jsonl(entry)
        return entry

    @staticmethod
    def _write_status(entry: dict):
        SHARED_DIR.mkdir(parents=True, exist_ok=True)
        try:
            STATUS_FILE.write_text(json.dumps(entry, indent=2))
        except IOError as e:
            log.warning(f"[ElasticAnalyst] Status write failed: {e}")

    @staticmethod
    def _append_jsonl(entry: dict):
        SHARED_DIR.mkdir(parents=True, exist_ok=True)
        try:
            with open(LOG_JSONL, "a") as f:
                f.write(json.dumps(entry) + "\n")
        except IOError as e:
            log.warning(f"[ElasticAnalyst] JSONL append failed: {e}")


# ─── Alert IO ─────────────────────────────────────────────────────────────────

def load_alerts() -> list[dict]:
    if not ALERTS_FILE.exists():
        return []
    try:
        return json.loads(ALERTS_FILE.read_text())
    except (json.JSONDecodeError, IOError):
        return []


# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
    signal.signal(signal.SIGINT,  lambda s, f: sys.exit(0))

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    log.info("ElasticAnalyst starting.")
    log.info(f"DEEP features ({len(DEEP_FEATURES)}): {DEEP_FEATURES}")
    log.info(f"LEAN features ({len(LEAN_FEATURES)}): {LEAN_FEATURES}")
    log.info(
        f"Tier thresholds — CPU>{CPU_LEAN_THRESHOLD}%, "
        f"battery≤{BATTERY_LEAN_THRESHOLD}%, thermal>{THERMAL_LEAN_THRESHOLD}°C → LEAN"
    )

    analyst = ElasticAnalyst()
    analyst.start()

    while True:
        try:
            alerts = load_alerts()
            result = analyst.analyze(alerts)
            tier   = result["tier"]
            score  = result["anomaly_score"]
            nf     = result["n_features"]
            lvl    = log.warning if result["is_anomaly"] else log.info
            lvl(
                f"[{tier}/{nf}f] score={score:.4f} "
                f"{'⚠ ANOMALY' if result['is_anomaly'] else '✅ Normal'} "
                f"alerts={result['features'].get('alert_count', 0)} "
                f"drift={result['drift_detected']}"
            )
        except Exception as e:
            log.error(f"Analysis error: {e}", exc_info=True)
        time.sleep(10)


# ─── Smoke Test ───────────────────────────────────────────────────────────────

def _smoke_test():
    """
    Self-contained smoke test — no live network required.
    Verifies: DEEP→LEAN tier switching, adaptive PHT params, JSONL output.
    """
    import tempfile, sys as _sys

    print("\n─── ElasticAnalyst Smoke Test ───\n")

    # Redirect file writes to a temp dir so smoke test doesn't touch shared/
    tmp = Path(tempfile.mkdtemp())
    global SHARED_DIR, STATUS_FILE, LOG_JSONL
    SHARED_DIR  = tmp
    STATUS_FILE = tmp / "elastic_status.json"
    LOG_JSONL   = tmp / "elastic_log.jsonl"

    rng = np.random.default_rng(42)

    def _make_alerts(n=30, attack=False):
        """Synthetic alert list for smoke test."""
        now = time.time()
        alerts = []
        for i in range(n):
            t = datetime.fromtimestamp(now - i * 2, tz=timezone.utc).isoformat()
            alerts.append({
                "timestamp": t,
                "type":      "PORT_SCAN_DETECTED" if attack else "UNUSUAL_OUTBOUND",
                "severity":  "CRITICAL" if attack else "MEDIUM",
                "src_ip":    f"10.0.0.{rng.integers(1, 50)}",
                "dst_port":  int(rng.integers(1024, 65535)),
                "proto":     "TCP",
            })
        return alerts

    analyst = ElasticAnalyst()

    # Test DEEP tier
    print("Test 1: DEEP tier (benign traffic)…")
    analyst._resource_monitor._tier = "DEEP"
    analyst._current_tier = "DEEP"
    analyst._model = analyst._build_model("DEEP")
    for _ in range(5):
        r = analyst.analyze(_make_alerts(20, attack=False))
    assert r["tier"] == "DEEP", "Expected DEEP tier"
    assert r["n_features"] == 15, f"Expected 15 features, got {r['n_features']}"
    print(f"  ✓ DEEP tier, {r['n_features']} features, score={r['anomaly_score']}")

    # Test LEAN tier switch
    print("Test 2: LEAN tier (simulated high CPU)…")
    analyst._resource_monitor._tier = "LEAN"
    for _ in range(5):
        r = analyst.analyze(_make_alerts(20, attack=True))
    assert r["tier"] == "LEAN", "Expected LEAN tier"
    assert r["n_features"] == 5, f"Expected 5 features, got {r['n_features']}"
    assert analyst._tier_switches >= 1, "Expected at least 1 tier switch"
    print(f"  ✓ LEAN tier, {r['n_features']} features, score={r['anomaly_score']}")

    # Test PHT param differentiation
    print("Test 3: PHT parameter adaptation…")
    deep_params = PHT_PARAMS["DEEP"]
    lean_params = PHT_PARAMS["LEAN"]
    assert lean_params["lambda_"] < deep_params["lambda_"], "LEAN λ should be tighter"
    assert lean_params["delta"]   > deep_params["delta"],   "LEAN δ should be larger"
    print(f"  ✓ DEEP λ={deep_params['lambda_']} δ={deep_params['delta']}")
    print(f"  ✓ LEAN λ={lean_params['lambda_']} δ={lean_params['delta']}")

    # Test 4: JSONL ablation log output…
    print("Test 4: JSONL ablation log output…")
    jsonl_path = LOG_JSONL
    assert jsonl_path.exists(), "JSONL log not created"
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line]
    assert len(rows) >= 10, f"Expected ≥10 JSONL rows, got {len(rows)}"
    tiers_logged = {r["tier"] for r in rows}
    assert "DEEP" in tiers_logged and "LEAN" in tiers_logged, "Expected both tiers in log"
    print(f"  ✓ JSONL rows: {len(rows)}, tiers logged: {tiers_logged}")
    print(f"  ✓ Ablation fields present: {list(rows[-1].keys())[:8]}…")

    print(f"\n✅ ElasticAnalyst smoke test passed.\n")
    print(f"JSONL log sample:\n{json.dumps(rows[-1], indent=2)[:500]}…\n")


if __name__ == "__main__":
    if "--smoke-test" in sys.argv:
        _smoke_test()
    else:
        main()
