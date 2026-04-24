#!/usr/bin/env python3
"""
ablation_study.py — Suite 3: Ablation Study Runner
IEEE Internet of Things Journal — Edge Security Analytics

Systematically enables/disables architecture pillars to prove individual value.

Configurations tested (7 total)
---------------------------------
  C0: Static OC-SVM              (no drift, no FL, no adaptive buffer)
  C1: OC-SVM + PHT Drift         (drift detection only)
  C2: OC-SVM + PHT + FL          (drift detection + federated learning)
  C3: OC-SVM + PHT + FL + XDP    (full system — reference latency only)

  BONUS (parameter sensitivity):
  C4: OC-SVM + PHT  — nu=0.01   (ultra-low FPR, check Recall tradeoff)
  C5: OC-SVM + PHT  — nu=0.10   (higher sensitivity, check FPR tradeoff)
  C6: OC-SVM + PHT  — W=100     (smaller buffer, test memory tradeoff)

Metrics logged per config
--------------------------
  Accuracy, Precision, Recall, F1-Score
  Drift events correctly responded to
  Memory delta (MB)
  Mean inference latency (ms/sample)

Output files
------------
  research_outputs/ablation_study.csv
  research_outputs/ablation_study.json

Usage
-----
  python3 scripts/ablation_study.py
  python3 scripts/ablation_study.py --samples 4000 --seed 7
"""

import argparse, csv, json, sys, time, tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analyst"))
sys.path.insert(0, str(ROOT / "shield"))
OUT_DIR = ROOT / "research_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DIM = 7

# ─── Dataset ──────────────────────────────────────────────────────────────────

def make_dataset(n=4000, attack_frac=0.25, drift_at=None, seed=42):
    """
    Generate labelled synthetic traffic with optional concept drift.

    drift_at : int or None
        Sample index at which attack traffic pattern shifts
        (simulates a new attack vector appearing mid-stream).
    """
    rng = np.random.default_rng(seed)
    rows, labels = [], []

    for i in range(n):
        is_attack = rng.random() < attack_frac

        # After drift_at: attack fingerprint changes (new attack type)
        post_drift = drift_at is not None and i >= drift_at

        if is_attack:
            if post_drift:
                # New attack: low scan count but very high ARP + entropy
                vec = np.array([
                    rng.poisson(10), rng.poisson(30), rng.poisson(20),
                    rng.poisson(2),  rng.poisson(10),
                    rng.uniform(6.5, 8.0), rng.beta(4, 2),
                ], dtype=np.float32)
            else:
                vec = np.array([
                    rng.poisson(40), rng.poisson(20), rng.poisson(5),
                    rng.poisson(15), rng.poisson(50),
                    rng.uniform(5.5, 8.0), rng.beta(5, 2),
                ], dtype=np.float32)
        else:
            vec = np.array([
                rng.poisson(2),   rng.poisson(3),   rng.poisson(0.1),
                rng.poisson(0.1), rng.poisson(5),
                rng.uniform(2.0, 4.0), rng.beta(1, 8),
            ], dtype=np.float32)

        rows.append(vec)
        labels.append(1 if is_attack else 0)

    return np.array(rows, dtype=np.float32), np.array(labels, dtype=int)


# ─── Metrics ──────────────────────────────────────────────────────────────────

def metrics(y_true, y_pred) -> dict:
    from sklearn.metrics import (accuracy_score, precision_score,
                                  recall_score, f1_score)
    return {
        "accuracy":  round(float(accuracy_score(y_true, y_pred)),            4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_true, y_pred, zero_division=0)),    4),
        "f1":        round(float(f1_score(y_true, y_pred, zero_division=0)),        4),
    }


def calibrate_threshold(model, rng, n=25):
    """Return empirical score threshold using small calibration set."""
    atk_s = [model.score(np.array([
        rng.poisson(40), rng.poisson(20), rng.poisson(5),
        rng.poisson(15), rng.poisson(50),
        rng.uniform(5.5, 8.0), rng.beta(5, 2),
    ], dtype=np.float32))[0] for _ in range(n)]
    ben_s = [model.score(np.array([
        rng.poisson(2),   rng.poisson(3),   rng.poisson(0.1),
        rng.poisson(0.1), rng.poisson(5),
        rng.uniform(2.0, 4.0), rng.beta(1, 8),
    ], dtype=np.float32))[0] for _ in range(n)]
    p5a, p95b = float(np.percentile(atk_s, 5)), float(np.percentile(ben_s, 95))
    return (p5a + p95b) / 2 if p5a > p95b else float(np.percentile(atk_s, 20))


def measure_mem_and_train(fn):
    tracemalloc.start()
    result = fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, peak / 1_048_576


def latency_ms(fn, n=300):
    t0 = time.perf_counter()
    for _ in range(n): fn()
    return round((time.perf_counter() - t0) / n * 1000, 4)


# ─── Configuration Runners ────────────────────────────────────────────────────

def run_config(name: str, description: str,
               X_train, y_train,
               X_test,  y_test,
               nu=0.05, window_size=200,
               enable_pht=True,
               enable_fl=False,
               fl_gateways=None,
               drift_at=None,
               seed=42) -> dict:
    """
    Run one ablation configuration and return a result dict.

    enable_pht  : Whether Page-Hinkley Test triggers retraining on drift
    enable_fl   : Whether federated weight sharing is applied
    fl_gateways : Pre-initialised list of gateway models for FL
    drift_at    : Index (in combined dataset) where concept drift was injected
    """
    from adaptive_ocsvm import AdaptiveOCSVM

    rng = np.random.default_rng(seed + 99)

    RETRAIN_INTERVAL = 50 if enable_pht else 10_000  # effectively disable interval if no PHT

    def _build_and_train():
        m = AdaptiveOCSVM(
            window_size=window_size,
            min_train_size=30,
            nu=nu,
            kernel="rbf",
            retrain_interval=RETRAIN_INTERVAL,
            # PHT disabled by setting extreme lambda so it never fires
            pht_delta=0.005 if enable_pht else 0.0,
            pht_lambda=50.0 if enable_pht else 1e12,
        )
        # Pre-warm on train set
        for vec in X_train:
            m.score(vec)
        return m

    model, mem_mb = measure_mem_and_train(_build_and_train)
    threshold = calibrate_threshold(model, rng)

    # FL round: apply averaged weights from sibling gateways
    if enable_fl and fl_gateways:
        all_w = [gw.get_model_weights() for gw in fl_gateways
                 if gw.get_model_weights() and gw.get_model_weights().get("support_vectors")]
        if all_w:
            total = sum(w["buffer_size"] for w in all_w)
            combined = np.vstack([
                np.array(w["support_vectors"]) * (w["buffer_size"] / total)
                for w in all_w
            ])
            if len(combined) > 150:
                rng2 = np.random.default_rng(seed)
                combined = combined[rng2.choice(len(combined), 150, replace=False)]
            model.apply_aggregated_weights({
                "support_vectors": combined.tolist(), "buffer_size": total
            })
            threshold = calibrate_threshold(model, rng)

    # Evaluate on test set
    scores, drift_events = [], []
    lats = []
    for i, vec in enumerate(X_test):
        t0 = time.perf_counter()
        s, d = model.score(vec)
        lats.append((time.perf_counter() - t0) * 1000)
        scores.append(s)
        drift_events.append(d)

    scores_arr = np.array(scores)
    y_pred = (scores_arr >= threshold).astype(int)

    m_dict = metrics(y_test, y_pred)

    # Drift response: were drift events correctly triggered near the drift boundary?
    drift_recovery = "N/A"
    if enable_pht and drift_at is not None:
        # drift_at is in the full dataset; test set starts at split
        split = len(X_train)
        test_drift_start = max(drift_at - split, 0)
        window_after_drift = 60      # check 60 samples after drift
        local = drift_events[test_drift_start:test_drift_start + window_after_drift]
        drift_recovery = sum(local)  # how many PHT fires in post-drift window

    status = model.get_status()

    return {
        "config":            name,
        "description":       description,
        **m_dict,
        "memory_delta_mb":   round(mem_mb, 2),
        "mean_latency_ms":   round(sum(lats)/len(lats), 4) if lats else 0.0,
        "retrain_count":     status["retrain_count"],
        "drift_count":       status["drift_count"],
        "drift_recovery_events": drift_recovery,
        "nu":                nu,
        "window_size":       window_size,
        "pht_enabled":       enable_pht,
        "fl_enabled":        enable_fl,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ablation Study — Suite 3")
    parser.add_argument("--samples", type=int, default=4000)
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()

    print("\n" + "═"*72)
    print("  Suite 3: Ablation Study Runner")
    print("  IEEE IoT Journal — Edge Security Analytics")
    print("═"*72)

    DRIFT_AT    = int(args.samples * 0.60)   # drift injected at 60% through data
    SPLIT_RATIO = 0.70

    # Dataset WITH concept drift
    print(f"\n  Generating dataset (n={args.samples}, drift_at={DRIFT_AT}) …")
    X_drift, y_drift = make_dataset(n=args.samples, attack_frac=0.25,
                                     drift_at=DRIFT_AT, seed=args.seed)
    split = int(len(X_drift) * SPLIT_RATIO)
    X_tr, X_te = X_drift[:split], X_drift[split:]
    y_tr, y_te = y_drift[:split], y_drift[split:]

    # Pre-build sibling FL gateways for C2
    from adaptive_ocsvm import AdaptiveOCSVM
    fl_gw1 = AdaptiveOCSVM(window_size=200, min_train_size=30, nu=0.05)
    fl_gw2 = AdaptiveOCSVM(window_size=200, min_train_size=30, nu=0.05)
    rng_fl = np.random.default_rng(args.seed + 500)
    # Each sibling gateway trains on slight variant of normal traffic
    for _ in range(100):
        fl_gw1.score(np.array([rng_fl.poisson(3), rng_fl.poisson(4), 0, 0,
                                rng_fl.poisson(6), rng_fl.uniform(2,4), rng_fl.beta(1,8)],
                               dtype=np.float32))
        fl_gw2.score(np.array([rng_fl.poisson(2), rng_fl.poisson(2), 0, 0,
                                rng_fl.poisson(4), rng_fl.uniform(2.5,4.5), rng_fl.beta(1,9)],
                               dtype=np.float32))

    configs = [
        # (name, description, nu, window_size, pht, fl)
        ("C0_static_ocsvm",       "Static OC-SVM (no drift, no FL)",
         0.05, 200, False, False, None),
        ("C1_ocsvm_pht",          "OC-SVM + PHT Drift Detection",
         0.05, 200, True,  False, None),
        ("C2_ocsvm_pht_fl",       "OC-SVM + PHT + Federated Learning",
         0.05, 200, True,  True,  [fl_gw1, fl_gw2]),
        ("C4_pht_nu001",          "OC-SVM + PHT — nu=0.01 (low-FPR)",
         0.01, 200, True,  False, None),
        ("C5_pht_nu010",          "OC-SVM + PHT — nu=0.10 (high-sensitivity)",
         0.10, 200, True,  False, None),
        ("C6_pht_W100",           "OC-SVM + PHT — Window=100 (small buffer)",
         0.05, 100, True,  False, None),
    ]

    results = []
    print(f"\n  Running {len(configs)} configurations on drift dataset …\n")

    for name, desc, nu, ws, pht, fl, gws in configs:
        print(f"  ▶ {name} …")
        try:
            r = run_config(
                name=name, description=desc,
                X_train=X_tr, y_train=y_tr,
                X_test=X_te,  y_test=y_te,
                nu=nu, window_size=ws,
                enable_pht=pht, enable_fl=fl,
                fl_gateways=gws, drift_at=DRIFT_AT,
                seed=args.seed,
            )
        except Exception as e:
            import traceback
            print(f"    ERROR: {e}")
            traceback.print_exc()
            r = {"config": name, "description": desc, "error": str(e)}
        results.append(r)
        if "error" not in r:
            print(f"    acc={r['accuracy']:.4f}  rec={r['recall']:.4f}  "
                  f"f1={r['f1']:.4f}  retrains={r['retrain_count']}  "
                  f"drift={r['drift_count']}  lat={r['mean_latency_ms']:.3f}ms")

    # ── Print summary table ────────────────────────────────────────────────
    print("\n\n  " + "─"*90)
    print(f"  {'Config':<26} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}  "
          f"{'RAM(MB)':>8}  {'Lat(ms)':>8}  {'Retrains':>8}  {'PHT':>4}  {'FL':>4}")
    print("  " + "─"*90)
    for r in results:
        if "error" in r:
            print(f"  {r['config']:<26}  ERROR"); continue
        marker = " ◀ FULL" if "fl" in r["config"] else ""
        print(f"  {r['config']:<26} "
              f"{r['accuracy']:>6.4f} {r['precision']:>6.4f} "
              f"{r['recall']:>6.4f} {r['f1']:>6.4f}  "
              f"{r['memory_delta_mb']:>8.2f}  {r['mean_latency_ms']:>8.4f}  "
              f"{r['retrain_count']:>8}  "
              f"{'✓' if r['pht_enabled'] else '✗':>4}  "
              f"{'✓' if r['fl_enabled'] else '✗':>4}{marker}")
    print("  " + "─"*90)

    # ── Novelty Ablation: C7 + C8 ─────────────────────────────────────────
    print("\n  Running novelty ablation configs (C7, C8)…\n")
    novelty_results = run_novelty_configs(
        X_train=X_tr, y_train=y_tr,
        X_test=X_te,  y_test=y_te,
        drift_at=DRIFT_AT, seed=args.seed,
    )
    results.extend(novelty_results)
    for r in novelty_results:
        if "error" not in r:
            print(
                f"  ▶ {r['config']:<26} "
                f"acc={r.get('accuracy', 'N/A')}  "
                f"rec={r.get('recall', 'N/A')}  "
                f"f1={r.get('f1', 'N/A')}  "
                f"trigger_rate={r.get('trigger_rate_pct', 'N/A')}%"
            )
        else:
            print(f"  ▶ {r['config']:<26} ERROR: {r.get('error')}")

    # ── Save ───────────────────────────────────────────────────────────────
    fields = ["config", "description", "accuracy", "precision", "recall", "f1",
              "memory_delta_mb", "mean_latency_ms", "retrain_count",
              "drift_count", "drift_recovery_events",
              "nu", "window_size", "pht_enabled", "fl_enabled",
              # Novelty fields (C7, C8)
              "feature_set", "tier", "trigger_rate_pct",
              "true_critical_blocks", "false_critical_blocks",
              "mean_trigger_latency_ms"]

    csv_path  = OUT_DIR / "ablation_study.csv"
    json_path = OUT_DIR / "ablation_study.json"

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(results)

    with open(json_path, "w") as f:
        json.dump({
            "suite": "ablation_study",
            "n_samples": args.samples, "seed": args.seed,
            "drift_at_sample": DRIFT_AT,
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "results": results,
        }, f, indent=2)

    print(f"\n  ✅ CSV  → {csv_path}")
    print(f"  ✅ JSON → {json_path}\n")


# ─── Novelty Ablation Runners (C7 + C8) ──────────────────────────────────────

def run_novelty_configs(X_train, y_train, X_test, y_test,
                        drift_at=None, seed=42) -> list:
    """
    Run C7 (Resource-Elastic OC-SVM) and C8 (Cross-Layer Correlation) ablation
    experiments and return a list of result dicts compatible with the main
    ablation CSV fieldset.

    C7 — Elastic OC-SVM Feature Elasticity
    ---------------------------------------
    Compares model performance when forced into LEAN (5-feature) vs DEEP
    (15-feature) mode. Demonstrates that adaptive PHT compensates for the
    information loss during resource contention.

    C8 — Cross-Layer Correlation Precision/Recall
    ---------------------------------------------
    Evaluates the correlation trigger against synthetic event streams:
      TP: trigger fires when net_score>0.7 AND suspicious syscall present
      FP: trigger fires when net_score>0.7 AND only benign syscalls
      FN: trigger absent when net_score>0.7 AND suspicious syscall present
    """
    from adaptive_ocsvm import AdaptiveOCSVM
    from elastic_analyst import (
        ElasticFeatureSelector, DEEP_FEATURES, LEAN_FEATURES, PHT_PARAMS
    )
    from correlation_engine import CorrelationEngine, NetworkAnomalyBus

    results = []
    rng     = np.random.default_rng(seed + 7777)

    # ─── C7: Elastic OCSVM (LEAN tier) ───────────────────────────────────────
    print("  ▶ C7_elastic_ocsvm …")
    try:
        c7 = _run_c7_elastic(X_train, y_train, X_test, y_test,
                              drift_at, seed, rng)
        results.append(c7)
    except Exception as e:
        import traceback; traceback.print_exc()
        results.append({"config": "C7_elastic_ocsvm",
                        "description": "Elastic OC-SVM (LEAN tier forced)",
                        "error": str(e)})

    # ─── C8: Cross-Layer Correlation ─────────────────────────────────────────
    print("  ▶ C8_cross_layer …")
    try:
        c8 = _run_c8_cross_layer(seed, rng)
        results.append(c8)
    except Exception as e:
        import traceback; traceback.print_exc()
        results.append({"config": "C8_cross_layer",
                        "description": "Cross-Layer Correlation Engine",
                        "error": str(e)})

    return results


def _run_c7_elastic(X_train, y_train, X_test, y_test,
                    drift_at, seed, rng) -> dict:
    """
    C7: Force LEAN tier (5-feature) and measure accuracy / recall vs the
    full 7-feature baseline (C1). Demonstrates adaptive PHT compensation.
    """
    from adaptive_ocsvm import AdaptiveOCSVM
    from elastic_analyst import PHT_PARAMS
    import tracemalloc

    lean_params = PHT_PARAMS["LEAN"]

    def _build_lean_model():
        m = AdaptiveOCSVM(
            window_size=200, min_train_size=30, nu=0.05, kernel="rbf",
            retrain_interval=lean_params["retrain_interval"],
            pht_delta=lean_params["delta"],
            pht_lambda=lean_params["lambda_"],
        )
        # Use only top-5 features (columns 0-4 of existing 7-dim vectors)
        # Mapping: alert_count=0, scan_count=3, arp_count=2,
        #          port_entropy=5, severity_ratio=6
        LEAN_IDX = [0, 2, 3, 5, 6]
        for vec in X_train:
            m.score(vec[LEAN_IDX])
        return m, LEAN_IDX

    tracemalloc.start()
    model, LEAN_IDX = _build_lean_model()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    mem_mb = peak / 1_048_576

    # Calibrate threshold
    atk_scores = [model.score(rng.uniform(0.5, 1.0, 5).astype(np.float32))[0]
                  for _ in range(25)]
    ben_scores = [model.score(rng.uniform(0.0, 0.3, 5).astype(np.float32))[0]
                  for _ in range(25)]
    p5a  = float(np.percentile(atk_scores, 5))
    p95b = float(np.percentile(ben_scores, 95))
    threshold = (p5a + p95b) / 2 if p5a > p95b else float(np.percentile(atk_scores, 20))

    scores, lats = [], []
    for vec in X_test:
        t0 = time.perf_counter()
        s, _ = model.score(vec[LEAN_IDX])
        lats.append((time.perf_counter() - t0) * 1000)
        scores.append(s)

    y_pred = (np.array(scores) >= threshold).astype(int)
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    status = model.get_status()

    return {
        "config":          "C7_elastic_ocsvm",
        "description":     "Elastic OC-SVM — LEAN tier (5-feature, adaptive PHT λ=30)",
        "accuracy":        round(float(accuracy_score(y_test, y_pred)), 4),
        "precision":       round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":          round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1":              round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "memory_delta_mb": round(mem_mb, 2),
        "mean_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
        "retrain_count":   status["retrain_count"],
        "drift_count":     status["drift_count"],
        "drift_recovery_events": "N/A",
        "nu":              0.05,
        "window_size":     200,
        "pht_enabled":     True,
        "fl_enabled":      False,
        "feature_set":     "lean",
        "tier":            "LEAN",
        "trigger_rate_pct": None,
        "true_critical_blocks":  None,
        "false_critical_blocks": None,
        "mean_trigger_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
    }


def _run_c8_cross_layer(seed, rng) -> dict:
    """
    C8: Evaluate cross-layer correlation trigger on a synthetic event stream.
    Counts TP, FP, FN over 200 evaluation rounds.
    """
    from correlation_engine import CorrelationEngine, NetworkAnomalyBus
    import random
    rnd = random.Random(seed + 88)

    # Stub syscall monitor that we control
    class _SynthMonitor:
        def __init__(self):
            self._next_events = []
        def get_recent_events(self, since_ns):
            return self._next_events
        def set_events(self, events):
            self._next_events = events

    # Null shield (no-op)
    class _NullShield:
        @staticmethod
        def block_ip(ip, reason="", ttl_seconds=0): return True

    net_bus = NetworkAnomalyBus()
    monitor = _SynthMonitor()
    engine  = CorrelationEngine(
        net_bus=net_bus,
        syscall_monitor=monitor,
        shield_module=_NullShield(),
        dry_run=False,
    )

    import sys as _sys
    _sys.path.insert(0, str(ROOT / "shield"))
    from ebpf_system_monitor import make_event as _mke
    SUS_EVT = [_mke("execve", 999, "bash", "/bin/sh")]
    BENIGN_EVT = [_mke("execve", 100, "sshd", "/usr/sbin/sshd")]
    BENIGN_EVT[0]["suspicious"] = False

    N = 200
    tp = fp = fn = tn = 0
    lats = []

    for _ in range(N):
        high_net   = rnd.random() < 0.50   # 50% of rounds have high net score
        has_syscall = rnd.random() < 0.50  # 50% of rounds have suspicious syscall

        net_score = rnd.uniform(0.75, 0.99) if high_net else rnd.uniform(0.0, 0.68)
        net_bus.push(score=net_score, flagged_ips=["10.0.0.99"],
                     tier="DEEP", feature_set="deep")
        monitor.set_events(SUS_EVT if has_syscall else BENIGN_EVT)

        t0  = time.perf_counter()
        rec = engine.evaluate_once()
        lats.append((time.perf_counter() - t0) * 1000)

        triggered = rec["action"] == "IMMEDIATE_CRITICAL_BLOCK"
        ground_truth = high_net and has_syscall

        if triggered and ground_truth:     tp += 1
        elif triggered and not ground_truth: fp += 1
        elif not triggered and ground_truth: fn += 1
        else:                               tn += 1

    precision_c8 = tp / max(tp + fp, 1)
    recall_c8    = tp / max(tp + fn, 1)
    f1_c8        = 2 * precision_c8 * recall_c8 / max(precision_c8 + recall_c8, 1e-9)
    trigger_rate = (tp + fp) / N * 100

    return {
        "config":          "C8_cross_layer",
        "description":     "Cross-Layer Correlation (net>0.7 + syscall, 500ms window)",
        "accuracy":        round((tp + tn) / N, 4),
        "precision":       round(precision_c8, 4),
        "recall":          round(recall_c8, 4),
        "f1":              round(f1_c8, 4),
        "memory_delta_mb": 0.0,
        "mean_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
        "retrain_count":   0,
        "drift_count":     0,
        "drift_recovery_events": "N/A",
        "nu":              None,
        "window_size":     None,
        "pht_enabled":     False,
        "fl_enabled":      False,
        "feature_set":     "cross_layer",
        "tier":            "MIXED",
        "trigger_rate_pct": round(trigger_rate, 2),
        "true_critical_blocks":  tp,
        "false_critical_blocks": fp,
        "mean_trigger_latency_ms": round(sum(lats) / len(lats), 4) if lats else 0.0,
    }


if __name__ == "__main__":
    main()
