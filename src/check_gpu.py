"""Check whether TensorFlow can see your NVIDIA GPU.

Run this BEFORE training:
    python src/check_gpu.py
"""
from __future__ import annotations

import tensorflow as tf


def main() -> None:
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version: {tf.keras.__version__}")
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print("GPU(s) found:")
        for gpu in gpus:
            print(f"  - {gpu.name}")
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
                print("    memory growth enabled")
            except RuntimeError as exc:
                print(f"    memory growth already set: {exc}")
        print("\nYou are ready to train on GPU.")
    else:
        print("NO GPU FOUND.")
        print("On native Windows, TensorFlow >=2.11 has no GPU support.")
        print("Use WSL2 with `tensorflow[and-cuda]`, or the DirectML plugin with Python 3.10.")
        print("See README.md section 'GPU training on your GTX 1650 Super'.")


if __name__ == "__main__":
    main()
