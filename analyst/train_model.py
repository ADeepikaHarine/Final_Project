#!/usr/bin/env python3
"""
Model Trainer — Synthetic TFLite Traffic Model
Part of Small City Edge Security Analytics (macOS Native)

Generates a simple neural network trained on synthetic normal/anomalous traffic
feature vectors and exports it to traffic_model.tflite.

Run this once:  python3 train_model.py
"""

import json
import os
import sys
from pathlib import Path

MODEL_OUT = Path(__file__).parent / "model" / "traffic_model.tflite"

# Feature vector layout:
#  [alert_count, unique_ips, arp_count, scan_count, outbound_count, port_entropy, severity_ratio]
# All normalized to 0–1

import numpy as np

def generate_dataset(n_normal=800, n_anomaly=200, seed=42):
    rng = np.random.default_rng(seed)

    # Normal traffic: low counts, low entropy variation
    normal = rng.normal(
        loc=[0.05, 0.03, 0.00, 0.00, 0.04, 0.20, 0.01],
        scale=[0.03, 0.02, 0.01, 0.01, 0.02, 0.05, 0.01],
        size=(n_normal, 7),
    ).clip(0.0, 1.0).astype(np.float32)

    # Anomalous: high scan count, many IPs, high entropy, ARP events
    anomaly = rng.normal(
        loc=[0.60, 0.50, 0.30, 0.70, 0.40, 0.75, 0.50],
        scale=[0.15, 0.15, 0.15, 0.20, 0.15, 0.10, 0.20],
        size=(n_anomaly, 7),
    ).clip(0.0, 1.0).astype(np.float32)

    X = np.vstack([normal, anomaly])
    y = np.array([0.0] * n_normal + [1.0] * n_anomaly, dtype=np.float32)

    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def train_and_export():
    try:
        import tensorflow as tf
    except ImportError:
        print("TensorFlow not available. Skipping model training.")
        print("The Analyst service will use statistical Z-score fallback.")
        return False

    print("Generating synthetic training dataset…")
    X, y = generate_dataset()

    print("Building model…")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(7,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    print("Training…")
    model.fit(X, y, epochs=20, batch_size=32, validation_split=0.15, verbose=1)

    # Export to TFLite
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_model = converter.convert()
    MODEL_OUT.write_bytes(tflite_model)
    print(f"✅ Model exported to {MODEL_OUT} ({MODEL_OUT.stat().st_size} bytes)")
    return True


if __name__ == "__main__":
    success = train_and_export()
    sys.exit(0 if success else 1)
