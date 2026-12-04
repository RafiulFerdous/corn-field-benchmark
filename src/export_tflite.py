"""Export a trained Keras model to a quantized TFLite file for mobile deployment.

Usage:
    python src/export_tflite.py --model experiments/runs/<run>/best.keras
"""
from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", default="deployment/model.tflite")
    args = parser.parse_args()

    model = tf.keras.models.load_model(ROOT / args.model)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic-range quantization
    tflite = converter.convert()

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite)
    print(f"Wrote {out} ({len(tflite) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
