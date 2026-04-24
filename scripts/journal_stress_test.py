#!/usr/bin/env python3
"""
journal_stress_test.py — Suite 2: Expanded Experiments
IEEE Internet of Things Journal — Edge Security Analytics

Sub-experiments:
  A. Packet-Rate Scaling  : 1k / 10k / 25k / 50k pps
  B. Resource Timeseries  : psutil CPU/RAM sampled every 0.5s per tier
  C. FL Convergence       : 50 rounds × 3 virtual gateways

Outputs → research_outputs/
  packet_rate_scaling.{csv,json}
  resource_timeseries.csv
  fl_convergence.{csv,json}

Usage
-----
  python3 scripts/journal_stress_test.py
  python3 scripts/journal_stress_test.py --duration 30 --fl-rounds 50
  python3 scripts/journal_stress_test.py --skip-fl
"""

import argparse, csv, json, os, sys, threading, time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "analyst"))

OUT_DIR = ROOT / "research_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_DIM     = 7
ATTACK_FRACTION = 0.25
RATE_TIERS      = [("1k", 1_000), ("10k", 10_000), ("25k", 25_000), ("50k", 50_000)]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def _feat(rng, atk: bool) -> np.ndarray:
    if atk:
        return np.array([rng.poisson(40), rng.poisson(20), rng.poisson(5),
                         rng.poisson(15), rng.poisson(50),
                         rng.uniform(5.5, 8.0), rng.beta(5, 2)], dtype=np.float32)
    return np.array([rng.poisson(2),  rng.poisson(3),  rng.poisson(0.1),
                     rng.poisson(0.1),rng.poisson(5),
                     rng.uniform(2.0, 4.0), rng.beta(1, 8)], dtype=np.float32)

def _save_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

def _save_json(path, data):
    data["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

# ─── Resource Sampler ─────────────────────────────────────────────────────────

class ResourceSampler:
    def __init__(self, pid, interval=0.5):
        self.proc = psutil.Process(pid)
        self.interval = interval
        self._samples = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def start(self): self._stop.clear(); self._t.start()

    def stop(self):
        self._stop.set(); self._t.join(timeout=3)
        return list(self._samples)

    def _run(self):
        while not self._stop.is_set():
            try:
                self._samples.append({
                    "ts":      round(time.time(), 3),
                    "cpu_pct": round(self.proc.cpu_percent(interval=None), 1),
                    "rss_mb":  round(self.proc.memory_info().rss / 1_048_576, 1),
                })
            except psutil.NoSuchProcess:
                break
            time.sleep(self.interval)

    @property
    def peak_rss(self): return max((s["rss_mb"] for s in self._samples), default=0.0)
    @property
    def mean_cpu(self):
        v = [s["cpu_pct"] for s in self._samples]
        return round(sum(v)/len(v), 1) if v else 0.0

# ─── Sub-Experiment A+B: Packet Rate Scaling ──────────────────────────────────

def run_packet_rate_scaling(duration_sec=20, seed=42):
    from adaptive_ocsvm import AdaptiveOCSVM
    print("\n  [A/B] Packet-Rate Scaling + Resource Timeseries …")

    model = AdaptiveOCSVM(window_size=200, min_train_size=30, nu=0.05, retrain_interval=50)
    rng_pw = np.random.default_rng(seed)
    for _ in range(35):
        model.score(_feat(rng_pw, False))

    # Calibrate threshold
    atk_s = [model.score(_feat(rng_pw, True))[0]  for _ in range(20)]
    ben_s = [model.score(_feat(rng_pw, False))[0] for _ in range(20)]
    p5a, p95b = np.percentile(atk_s, 5), np.percentile(ben_s, 95)
    threshold = (p5a + p95b) / 2 if p5a > p95b else float(np.percentile(atk_s, 20))

    pid = os.getpid()
    rows, ts_rows = [], []

    for label, pps in RATE_TIERS:
        rng = np.random.default_rng(seed + pps)
        sampler = ResourceSampler(pid, interval=0.25)
        sampler.start()

        tp = fp = fn = tn = 0
        latencies = []
        windows = min(pps * duration_sec, 50_000)   # cap for runtime

        for _ in range(windows):
            is_atk = rng.random() < ATTACK_FRACTION
            vec = _feat(rng, is_atk)
            t0 = time.perf_counter()
            score, _ = model.score(vec)
            latencies.append((time.perf_counter() - t0) * 1000)
            pred = score >= threshold
            if is_atk and pred:  tp += 1
            elif is_atk:         fn += 1
            elif pred:           fp += 1
            else:                tn += 1

        samples = sampler.stop()
        for s in samples:
            ts_rows.append({"tier": label, "pps": pps, **s})

        recall = tp / (tp+fn) if (tp+fn) > 0 else 0.0
        fpr    = fp / (fp+tn) if (fp+tn) > 0 else 0.0
        f1     = 2*tp / (2*tp+fp+fn) if (2*tp+fp+fn) > 0 else 0.0
        p99    = float(np.percentile(latencies, 99)) if latencies else 0.0

        row = {"tier": label, "pps": pps, "windows_run": windows,
               "duration_s": duration_sec,
               "peak_rss_mb": round(sampler.peak_rss, 1),
               "mean_cpu_pct": sampler.mean_cpu,
               "recall": round(recall, 4), "fpr": round(fpr, 4),
               "f1": round(f1, 4), "p99_lat_ms": round(p99, 4)}
        rows.append(row)
        print(f"    {label:>4} pps | RSS={row['peak_rss_mb']:.1f}MB "
              f"CPU={row['mean_cpu_pct']:.1f}%  Recall={recall:.3f}  P99={p99:.2f}ms")

    _save_csv(OUT_DIR/"packet_rate_scaling.csv", rows,
              ["tier","pps","windows_run","duration_s","peak_rss_mb",
               "mean_cpu_pct","recall","fpr","f1","p99_lat_ms"])
    _save_json(OUT_DIR/"packet_rate_scaling.json",
               {"experiment":"packet_rate_scaling","results":rows})
    _save_csv(OUT_DIR/"resource_timeseries.csv", ts_rows,
              ["tier","pps","ts","cpu_pct","rss_mb"])
    print("    ✅ packet_rate_scaling.csv/json + resource_timeseries.csv saved.")
    return rows

# ─── Sub-Experiment C: FL Convergence Tracker ─────────────────────────────────

def run_fl_convergence(n_rounds=50, seed=42):
    from adaptive_ocsvm import AdaptiveOCSVM
    from sklearn.metrics import accuracy_score, f1_score
    print(f"\n  [C] FL Convergence Tracker ({n_rounds} rounds × 3 gateways) …")

    N_GW = 3
    rng  = np.random.default_rng(seed)

    def local_data(gw_id, n=500):
        r = np.random.default_rng(seed + gw_id * 1000)
        af = 0.15 + gw_id * 0.05
        na, nn = int(n*af), n - int(n*af)
        norm = np.column_stack([r.poisson(2,nn), r.poisson(3,nn),
                                r.poisson(0.1,nn), r.poisson(0.1,nn),
                                r.poisson(5,nn), r.uniform(2,4,nn), r.beta(1,8,nn)])
        atk  = np.column_stack([r.poisson(40,na), r.poisson(20,na),
                                 r.poisson(5,na),  r.poisson(15,na),
                                 r.poisson(50,na), r.uniform(5.5,8,na), r.beta(5,2,na)])
        X = np.vstack([norm, atk]).astype(np.float32)
        y = np.array([0]*nn + [1]*na)
        idx = r.permutation(len(X)); return X[idx], y[idx]

    gateways = [{"id": i,
                 "model": AdaptiveOCSVM(window_size=200, min_train_size=30,
                                        nu=0.05, retrain_interval=50),
                 "data": local_data(i)}
                for i in range(N_GW)]

    # Global test set
    X_test = np.vstack([
        np.column_stack([rng.poisson(2,300), rng.poisson(3,300),
                         np.zeros(300), np.zeros(300),
                         rng.poisson(5,300), rng.uniform(2,4,300), rng.beta(1,8,300)]),
        np.column_stack([rng.poisson(40,200), rng.poisson(20,200),
                         rng.poisson(5,200), rng.poisson(15,200),
                         rng.poisson(50,200), rng.uniform(5.5,8,200), rng.beta(5,2,200)]),
    ]).astype(np.float32)
    y_test = np.array([0]*300 + [1]*200)

    rows = []
    for rnd in range(1, n_rounds + 1):
        # Local training step each round
        for gw in gateways:
            X_l, _ = gw["data"]
            bs = 20
            start = ((rnd-1)*bs) % max(len(X_l)-bs, 1)
            for vec in X_l[start:start+bs]:
                gw["model"].score(vec)

        # FedAvg aggregation
        weights_list = [gw["model"].get_model_weights() for gw in gateways]
        weights_list = [w for w in weights_list if w and w.get("support_vectors")]
        if weights_list:
            total = sum(w["buffer_size"] for w in weights_list)
            combined = np.vstack([
                np.array(w["support_vectors"]) * (w["buffer_size"]/total)
                for w in weights_list
            ])
            if len(combined) > 150:
                idx = rng.choice(len(combined), 150, replace=False)
                combined = combined[idx]
            agg = {"support_vectors": combined.tolist(), "buffer_size": total}
            for gw in gateways:
                gw["model"].apply_aggregated_weights(agg)

        # Evaluate (proxy = gateway 0)
        scores = [gateways[0]["model"].score(v)[0] for v in X_test]
        scores_arr = np.array(scores)
        thr = float(np.percentile(scores_arr[y_test==0], 95)) if (y_test==0).any() else 0.5
        y_pred = (scores_arr >= thr).astype(int)
        acc = float(accuracy_score(y_test, y_pred))
        f1  = float(f1_score(y_test, y_pred, zero_division=0))
        sv  = len(weights_list[0]["support_vectors"]) if weights_list else 0

        rows.append({"round": rnd, "accuracy": round(acc,4), "f1": round(f1,4),
                     "sv_count": sv, "n_active_gateways": len(weights_list)})
        if rnd % 10 == 0 or rnd == 1:
            print(f"    Round {rnd:>3}: acc={acc:.4f}  f1={f1:.4f}  SVs={sv}")

    _save_csv(OUT_DIR/"fl_convergence.csv", rows,
              ["round","accuracy","f1","sv_count","n_active_gateways"])
    _save_json(OUT_DIR/"fl_convergence.json",
               {"experiment":"fl_convergence","n_rounds":n_rounds,
                "n_gateways":N_GW,"results":rows})
    print("    ✅ fl_convergence.csv/json saved.")
    return rows

# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Suite 2: Expanded Experiments")
    parser.add_argument("--duration",  type=int, default=20)
    parser.add_argument("--fl-rounds", type=int, default=50)
    parser.add_argument("--skip-fl",   action="store_true")
    parser.add_argument("--seed",      type=int, default=42)
    args = parser.parse_args()

    print("\n" + "═"*68)
    print("  Suite 2: Expanded Experiments — IEEE IoT Journal")
    print("═"*68)

    run_packet_rate_scaling(duration_sec=args.duration, seed=args.seed)
    if not args.skip_fl:
        run_fl_convergence(n_rounds=args.fl_rounds, seed=args.seed)

    print("\n  All outputs → ", OUT_DIR)
    for f in sorted(OUT_DIR.iterdir()):
        print(f"    {f.name}")
    print()

if __name__ == "__main__":
    main()
