#!/usr/bin/env python3
"""
federated_aggregator.py — FedAvg Aggregation Server
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Implements a star-topology Federated Learning aggregator for OC-SVM
weight averaging across multiple edge gateways.

Privacy model:
  - Receives model weights (support vectors) ONLY — no raw packet data
  - Each gateway's local IP logs / alert payloads never leave the node
  - Aggregation is pure linear algebra on abstract feature-space vectors

Memory budget:
  - Per-node snapshot : ~50 KB (100 SVs × 7 dims × 8 B × 2 arrays)
  - 10 gateways       : ~500 KB
  - Flask overhead    : ~4 MB
  TOTAL               : ~5 MB ≪ 150 MB constraint

Usage:
  python3 scripts/federated_aggregator.py              # port 8765
  python3 scripts/federated_aggregator.py --port 9000  # custom port
  FL_AGGREGATOR_PORT=8765 python3 scripts/federated_aggregator.py

API:
  POST /weights          — gateway submits local weight snapshot
  GET  /aggregated       — get current global aggregated weights
  GET  /status           — server health + registered node count
"""

import argparse
import json
import logging
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [FL-AGGREGATOR] %(levelname)s — %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("/tmp/edgesecurity-fl-aggregator.log"),
    ],
)
log = logging.getLogger(__name__)

# ─── State ────────────────────────────────────────────────────────────────────
_lock = threading.Lock()
_node_weights: dict[str, dict] = {}       # node_id → weight snapshot
_aggregated: dict = {}                    # current global model
_round_number: int = 0
_last_aggregation_ts: float = 0.0

ROUND_INTERVAL_SEC = int(os.environ.get("FL_ROUND_INTERVAL", "60"))
MAX_GLOBAL_SVS = 150    # cap to bound memory on receiving nodes

# Output path for aggregation history (for paper logging)
ROOT = Path(__file__).parent.parent
FL_LOG_FILE = ROOT / "research_outputs" / "fl_aggregation_log.json"


# ─── FedAvg Algorithm ─────────────────────────────────────────────────────────

def fedavg_aggregate(node_weights: dict[str, dict]) -> dict:
    """
    Federated Averaging over OC-SVM support vectors.

    Algorithm:
      w_i = |buffer_i| / Σ_j |buffer_j|   (contribution weight by data quantity)
      SV_global = subsample( concat( w_i × SV_i for all i ) , MAX_GLOBAL_SVS )

    This approximates the effect of training a single global OC-SVM on the
    union of all nodes' local datasets, without centralising raw traffic data.

    Note: True FedAvg (McMahan et al., 2017) averages gradient updates.
    For OC-SVM (no gradient), we average the support vectors — the learned
    boundary anchors — which achieves analogous knowledge sharing.

    Parameters
    ----------
    node_weights : dict mapping node_id → weight snapshot dict
                   (must contain 'support_vectors' and 'buffer_size' keys)

    Returns
    -------
    dict with 'support_vectors', 'aggregated_at', 'node_count', 'round'
    """
    valid_nodes = {
        nid: w for nid, w in node_weights.items()
        if w.get("support_vectors")
    }
    if not valid_nodes:
        return {}

    # Compute contribution weights (proportional to local buffer size)
    buffer_sizes = {
        nid: max(w.get("buffer_size", len(w["support_vectors"])), 1)
        for nid, w in valid_nodes.items()
    }
    total_samples = sum(buffer_sizes.values())

    weighted_svs_list = []
    for nid, w in valid_nodes.items():
        svs = np.array(w["support_vectors"], dtype=np.float64)
        weight = buffer_sizes[nid] / total_samples
        # Scale SVs by contribution weight before concatenation
        weighted_svs_list.append(svs * weight)

    # Concatenate all weighted support vectors
    combined = np.vstack(weighted_svs_list)

    # Subsample to MAX_GLOBAL_SVS to bound receiver memory
    if len(combined) > MAX_GLOBAL_SVS:
        rng = np.random.default_rng(seed=int(time.time()) % 10000)
        idx = rng.choice(len(combined), MAX_GLOBAL_SVS, replace=False)
        combined = combined[idx]

    # L2-normalise rows so magnitude differences don't dominate distance
    norms = np.linalg.norm(combined, axis=1, keepdims=True).clip(min=1e-10)
    combined_normalised = combined / norms

    global _round_number
    _round_number += 1

    result = {
        "support_vectors": combined_normalised.tolist(),
        "global_sv_count": len(combined_normalised),
        "node_count": len(valid_nodes),
        "node_ids": list(valid_nodes.keys()),
        "round": _round_number,
        "aggregated_at": datetime.now(timezone.utc).isoformat(),
        "aggregated_at_unix": time.time(),
        "total_contribution_samples": total_samples,
    }

    log.info(
        f"[FL] Round {_round_number}: aggregated {len(valid_nodes)} nodes "
        f"→ {len(combined_normalised)} global SVs "
        f"(total samples: {total_samples})"
    )
    return result


def _append_aggregation_log(result: dict):
    """Persist aggregation round metadata for paper evidence."""
    FL_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        existing = json.loads(FL_LOG_FILE.read_text()) if FL_LOG_FILE.exists() else []
    except (json.JSONDecodeError, IOError):
        existing = []
    # Log summary (not full SVs — too large for a log file)
    summary = {k: v for k, v in result.items() if k != "support_vectors"}
    existing.append(summary)
    FL_LOG_FILE.write_text(json.dumps(existing, indent=2))


# ─── Aggregation daemon ────────────────────────────────────────────────────────

def aggregation_loop():
    """Background thread: runs FedAvg every ROUND_INTERVAL_SEC seconds."""
    global _aggregated, _last_aggregation_ts
    log.info(f"[FL] Aggregation daemon started (interval={ROUND_INTERVAL_SEC}s)")
    while True:
        time.sleep(ROUND_INTERVAL_SEC)
        with _lock:
            if not _node_weights:
                log.debug("[FL] No nodes registered yet — skipping round.")
                continue
            snapshot = dict(_node_weights)

        result = fedavg_aggregate(snapshot)
        if result:
            with _lock:
                _aggregated = result
                _last_aggregation_ts = time.time()
            _append_aggregation_log(result)


# ─── Flask API ────────────────────────────────────────────────────────────────

def create_app():
    try:
        from flask import Flask, request, jsonify
    except ImportError:
        log.error("Flask not installed. Run: pip install flask")
        sys.exit(1)

    app = Flask(__name__)

    @app.route("/weights", methods=["POST"])
    def receive_weights():
        """
        Gateway submits its local OC-SVM weight snapshot.

        Expected JSON body:
          {
            "node_id": "gateway_a",
            "weights": {
              "support_vectors": [[f1, f2, ..., f7], ...],
              "dual_coef": [[...], ...],
              "intercept": [...],
              "buffer_size": 200,
              "drift_count": 3,
              "nu": 0.05
            },
            "timestamp": 1710000000.0
          }
        """
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"error": "Invalid JSON"}), 400

        node_id = data.get("node_id", "unknown")
        weights = data.get("weights", {})

        if not weights.get("support_vectors"):
            return jsonify({"error": "No support_vectors in payload"}), 400

        with _lock:
            _node_weights[node_id] = weights
            n_nodes = len(_node_weights)

        log.info(
            f"[FL] Received weights from node='{node_id}' "
            f"(svs={len(weights['support_vectors'])}, "
            f"total_nodes={n_nodes})"
        )
        return jsonify({
            "status": "received",
            "node_id": node_id,
            "nodes_registered": n_nodes,
        })

    @app.route("/aggregated", methods=["GET"])
    def get_aggregated():
        """Return current globally aggregated weights."""
        with _lock:
            return jsonify(_aggregated)

    @app.route("/status", methods=["GET"])
    def get_status():
        """Health check and server metadata."""
        with _lock:
            return jsonify({
                "service": "fl_aggregator",
                "status": "running",
                "registered_nodes": list(_node_weights.keys()),
                "node_count": len(_node_weights),
                "current_round": _round_number,
                "last_aggregation": (
                    datetime.fromtimestamp(_last_aggregation_ts, tz=timezone.utc).isoformat()
                    if _last_aggregation_ts else None
                ),
                "global_sv_count": len(_aggregated.get("support_vectors", [])),
                "round_interval_sec": ROUND_INTERVAL_SEC,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            })

    return app


# ─── Entrypoint ───────────────────────────────────────────────────────────────

def main():
    global ROUND_INTERVAL_SEC  # must be declared before any read of the name in this scope

    parser = argparse.ArgumentParser(
        description="Federated Learning aggregator for OC-SVM weight averaging."
    )
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("FL_AGGREGATOR_PORT", 8765)))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--round-interval", type=int, default=ROUND_INTERVAL_SEC)
    args = parser.parse_args()

    ROUND_INTERVAL_SEC = args.round_interval

    log.info(f"[FL] Starting aggregator on {args.host}:{args.port}")
    log.info(f"[FL] Aggregation round interval: {ROUND_INTERVAL_SEC}s")
    log.info(f"[FL] Max global SVs per round: {MAX_GLOBAL_SVS}")

    # Start background aggregation daemon
    daemon = threading.Thread(target=aggregation_loop, daemon=True, name="fl-aggregator")
    daemon.start()

    app = create_app()
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
