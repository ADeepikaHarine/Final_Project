#!/usr/bin/env python3
"""
fl_client.py — Federated Learning Client
Part of Small City Edge Security Analytics — IEEE IoT Journal Upgrade

Handles the client-side FL synchronisation from analyst.py:
  1. POST local OC-SVM weights to the aggregator (no raw packets)
  2. GET aggregated global weights and apply them to the local model

Privacy guarantee: only model weights (support vectors, dual coefficients)
leave the node. Raw packet captures, IP addresses in block logs, and alert
payloads never cross node boundaries — satisfying GDPR/edge-privacy requirements.

Memory: requests library ≈ 2 MB overhead. FL payload ≤ 150 SVs × 7 dims × 8 B
= ~8.4 KB per round — negligible bandwidth.
"""

import logging
import socket
import time
from typing import Optional

log = logging.getLogger(__name__)

# ─── Configuration ────────────────────────────────────────────────────────────
# Override via environment variables for multi-node deployments
import os

AGGREGATOR_HOST = os.environ.get("FL_AGGREGATOR_HOST", "localhost")
AGGREGATOR_PORT = int(os.environ.get("FL_AGGREGATOR_PORT", "8765"))
AGGREGATOR_URL  = f"http://{AGGREGATOR_HOST}:{AGGREGATOR_PORT}"

FL_SYNC_INTERVAL  = int(os.environ.get("FL_SYNC_INTERVAL", "300"))   # seconds
FL_REQUEST_TIMEOUT = 5   # seconds; fast-fail to avoid blocking analyst loop
FL_ENABLED = os.environ.get("FL_ENABLED", "true").lower() == "true"

# Unique node identity (hostname-based; replace with UUID in production)
NODE_ID = os.environ.get("FL_NODE_ID", socket.gethostname())


# ─── FL Sync ─────────────────────────────────────────────────────────────────

def push_weights(ocsvm_model) -> bool:
    """
    POST this node's OC-SVM weight snapshot to the aggregator.

    The payload contains only support_vectors, dual_coef, and intercept
    — the mathematical boundary learned from local traffic features.
    No IP addresses, packet payloads, or alert data are included.

    Returns True on success, False on any network / server error.
    """
    if not FL_ENABLED:
        return False

    weights = ocsvm_model.get_model_weights()
    if not weights:
        log.debug("[FL] No weights to push (model not yet fitted).")
        return False

    try:
        import requests
        payload = {
            "node_id": NODE_ID,
            "weights": weights,
            "timestamp": time.time(),
        }
        r = requests.post(
            f"{AGGREGATOR_URL}/weights",
            json=payload,
            timeout=FL_REQUEST_TIMEOUT,
        )
        if r.status_code == 200:
            resp = r.json()
            log.info(
                f"[FL] ✅ Pushed weights to aggregator "
                f"(node={NODE_ID}, registered_nodes={resp.get('nodes_registered', '?')}, "
                f"svs={len(weights.get('support_vectors', []))})"
            )
            return True
        log.warning(f"[FL] Push failed: HTTP {r.status_code} — {r.text[:200]}")
        return False

    except ImportError:
        log.warning("[FL] 'requests' library not installed. FL disabled.")
        return False
    except Exception as e:
        log.debug(f"[FL] Push error (aggregator may be offline): {e}")
        return False


def pull_and_apply_weights(ocsvm_model) -> bool:
    """
    GET aggregated global weights from the aggregator and apply them.

    Applies via AdaptiveOCSVM.apply_aggregated_weights(), which seeds
    the local sliding buffer with global SVs and triggers a retrain.
    This preserves local adaptation while incorporating cross-node knowledge.

    Returns True if weights were received and applied successfully.
    """
    if not FL_ENABLED:
        return False

    try:
        import requests
        r = requests.get(
            f"{AGGREGATOR_URL}/aggregated",
            timeout=FL_REQUEST_TIMEOUT,
        )
        if r.status_code == 200:
            data = r.json()
            if data and data.get("support_vectors"):
                ocsvm_model.apply_aggregated_weights(data)
                node_count = data.get("node_count", "?")
                sv_count = len(data.get("support_vectors", []))
                log.info(
                    f"[FL] ✅ Applied aggregated weights "
                    f"(global_svs={sv_count}, aggregated_from={node_count} nodes)"
                )
                return True
            log.debug("[FL] Aggregated weights not yet available (first round pending).")
            return False
        log.warning(f"[FL] Pull failed: HTTP {r.status_code}")
        return False

    except ImportError:
        log.warning("[FL] 'requests' library not installed. FL disabled.")
        return False
    except Exception as e:
        log.debug(f"[FL] Pull error (aggregator may be offline): {e}")
        return False


def sync_round(ocsvm_model) -> dict:
    """
    Execute one full FL synchronisation round: push local weights, pull global.

    Returns a summary dict for logging and latency tracking.
    """
    t_start = time.time()
    pushed  = push_weights(ocsvm_model)
    pulled  = pull_and_apply_weights(ocsvm_model)
    elapsed = round((time.time() - t_start) * 1000, 2)

    return {
        "node_id": NODE_ID,
        "pushed": pushed,
        "pulled": pulled,
        "round_latency_ms": elapsed,
        "timestamp": time.time(),
    }


# ─── Lightweight availability check ──────────────────────────────────────────

def aggregator_reachable() -> bool:
    """Non-blocking TCP probe to avoid waiting FL_REQUEST_TIMEOUT on timeout."""
    try:
        sock = socket.create_connection(
            (AGGREGATOR_HOST, AGGREGATOR_PORT), timeout=1.0
        )
        sock.close()
        return True
    except OSError:
        return False
