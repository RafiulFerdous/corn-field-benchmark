"""Config-driven training for corn leaf disease classification.

Usage:
    python src/train.py --config configs/efficientnet_b0.yaml
    python src/train.py --config configs/baseline_cnn.yaml --epochs 1 --limit 200   # smoke test

Reads a split CSV produced by make_splits.py. Saves model + history to experiments/runs/<run_name>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import yaml
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[1]
AUTOTUNE = tf.data.AUTOTUNE


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def configure_gpu() -> None:
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    print(f"GPU devices: {[g.name for g in gpus] if gpus else 'NONE (CPU only)'}")


def preprocess_for(model_name: str):
    # TensorFlow-native preprocessing so it works both in tf.data and inside Lambda layers.
    if model_name in {"efficientnetb0", "mobilenetv3small"}:
        return lambda x: (x / 127.5) - 1.0  # ImageNet 'tf' mode
    return lambda x: x / 255.0


def make_dataset(df: pd.DataFrame, img_size: int, batch: int, preprocess, shuffle: bool, augment: bool) -> tf.data.Dataset:
    paths = [str(ROOT / p) for p in df["relative_path"]]
    labels = df["class_idx"].to_numpy()

    def load(path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.cast(image, tf.float32)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(min(len(df), 1000), reshuffle_each_iteration=True)

    # Augmentation lives inside the model (build_model) so it only runs during training.

    def prepare(image, label):
        image = preprocess(image)
        return image, tf.one_hot(label, 4)

    ds = ds.map(prepare, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch).prefetch(AUTOTUNE)


def build_model(cfg: dict) -> keras.Model:
    name = cfg["model"]
    size = cfg["img_size"]
    inputs = keras.Input((size, size, 3))
    x = inputs

    if cfg.get("augmentation", True):
        x = keras.layers.RandomFlip("horizontal_and_vertical")(x)
        x = keras.layers.RandomRotation(0.12)(x)
        x = keras.layers.RandomZoom(0.15)(x)

    pre = preprocess_for(name)
    x = keras.layers.Lambda(pre)(x)

    if name == "custom_cnn":
        for filters in (32, 64, 128):
            x = keras.layers.Conv2D(filters, 3, padding="same")(x)
            x = keras.layers.BatchNormalization()(x)
            x = keras.layers.Activation("relu")(x)
            x = keras.layers.MaxPooling2D()(x)
        x = keras.layers.GlobalAveragePooling2D()(x)
        x = keras.layers.Dropout(cfg.get("dropout", 0.3))(x)
        x = keras.layers.Dense(128, activation="relu")(x)
    elif name == "efficientnetb0":
        base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
        base.trainable = False
        x = keras.layers.GlobalAveragePooling2D()(base.output)
        x = keras.layers.Dropout(cfg.get("dropout", 0.3))(x)
    elif name == "mobilenetv3small":
        base = keras.applications.MobileNetV3Small(include_top=False, weights="imagenet", input_tensor=x)
        base.trainable = False
        x = keras.layers.GlobalAveragePooling2D()(base.output)
        x = keras.layers.Dropout(cfg.get("dropout", 0.3))(x)
    else:
        raise ValueError(f"Unknown model: {name}")

    outputs = keras.layers.Dense(cfg["num_classes"], activation="softmax")(x)
    return keras.Model(inputs, outputs, name=name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int, help="Override config epochs")
    parser.add_argument("--limit", type=int, help="Limit images per split (smoke test)")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.epochs:
        cfg["epochs"] = args.epochs
    cfg["limit"] = args.limit
    set_seed(cfg["seed"])
    configure_gpu()

    split_df = pd.read_csv(ROOT / cfg["split"])
    if args.limit:
        split_df = split_df.sample(frac=1, random_state=cfg["seed"]).groupby("split", group_keys=False).head(args.limit)

    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    print(f"train={len(train_df)} val={len(val_df)}")

    pre = preprocess_for(cfg["model"])
    train_ds = make_dataset(train_df, cfg["img_size"], cfg["batch_size"], pre, True, cfg.get("augmentation", True))
    val_ds = make_dataset(val_df, cfg["img_size"], cfg["batch_size"], pre, False, False)

    model = build_model(cfg)
    model.compile(
        optimizer=keras.optimizers.Adam(cfg["learning_rate"]),
        loss="categorical_crossentropy",  # correct for 4 mutually exclusive classes
        metrics=["accuracy"],
    )
    model.summary()

    run_name = cfg.get("run_name") or f"{cfg['model']}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir = ROOT / cfg.get("output_dir", "experiments/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    callbacks = [
        keras.callbacks.ModelCheckpoint(out_dir / "best.keras", monitor="val_loss", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"], restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        keras.callbacks.CSVLogger(out_dir / "history.csv"),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg["epochs"],
        callbacks=callbacks,
        verbose=1,
    )

    model.save(out_dir / "last.keras")
    with (out_dir / "final_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for key, values in history.history.items():
            w.writerow([key, values[-1]])

    print(f"Saved run to {out_dir}")


if __name__ == "__main__":
    main()
