"""PyTorch training with native Windows CUDA support.

Same configs / splits / class order as train.py, but runs on your GTX 1650 Super
without WSL. Uses AMP (fp16) so 4 GB VRAM is enough.

Usage:
    python src/train_torch.py --config configs/smoke.yaml --limit 200
    python src/train_torch.py --config configs/baseline_cnn.yaml
    python src/train_torch.py --config configs/efficientnet_b0.yaml
    python src/train_torch.py --config configs/mobilenetv3.yaml
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
CLASS_MAP = json.loads((ROOT / "data" / "class_map.json").read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LeafDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_size: int, train: bool, imagenet_norm: bool):
        self.paths = [str(ROOT / p) for p in df["relative_path"]]
        self.labels = df["class_idx"].to_numpy()
        mean = [0.485, 0.456, 0.406] if imagenet_norm else [0.5, 0.5, 0.5]
        std = [0.229, 0.224, 0.225] if imagenet_norm else [0.5, 0.5, 0.5]
        ops = [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
        if train:
            ops = [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
            ] + ops[1:]
        self.tf = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        with Image.open(self.paths[idx]) as im:
            image = self.tf(im.convert("RGB"))
        return image, int(self.labels[idx])


def build_model(name: str, num_classes: int, pretrained: bool):
    if name == "custom_cnn":
        layers = []
        in_ch = 3
        for out_ch in (32, 64, 128):
            layers += [
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            in_ch = out_ch
        return nn.Sequential(
            *layers,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    weights = "DEFAULT" if pretrained else None

    def load(builder):
        try:
            return builder(weights=weights)
        except Exception as exc:  # e.g. no internet for ImageNet weights
            if pretrained:
                print(f"WARNING: ImageNet weights unavailable ({exc}); training from scratch")
            return builder(weights=None)

    if name == "efficientnetb0":
        model = load(models.efficientnet_b0)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_features, num_classes))
        return model
    if name == "mobilenetv3small":
        model = load(models.mobilenet_v3_small)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
        return model
    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--no-amp", action="store_true", help="Disable fp16 mixed precision")
    parser.add_argument("--class-weights", action="store_true", help="Weight CE loss by inverse class frequency")
    parser.add_argument("--label-smoothing", type=float, help="Label smoothing factor, e.g. 0.1")
    parser.add_argument("--run-suffix", help="Append a suffix to run_name (keeps prior runs intact)")
    parser.add_argument("--init", help="Checkpoint to warm-start from (fine-tuning)")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.class_weights:
        cfg["class_weights"] = True
    if args.label_smoothing is not None:
        cfg["label_smoothing"] = args.label_smoothing
    cfg["limit"] = args.limit
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("WARNING: no CUDA GPU found, training on CPU")
    use_amp = device.type == "cuda" and not args.no_amp
    print(f"AMP (fp16): {use_amp}")

    split_df = pd.read_csv(ROOT / cfg["split"])
    if args.limit:
        split_df = split_df.sample(frac=1, random_state=cfg["seed"]).groupby("split", group_keys=False).head(args.limit)
    train_df = split_df[split_df["split"] == "train"].reset_index(drop=True)
    val_df = split_df[split_df["split"] == "val"].reset_index(drop=True)
    print(f"Images -> train: {len(train_df)} | val: {len(val_df)}")

    init_path = args.init or cfg.get("init_checkpoint")
    pretrained = cfg["model"] != "custom_cnn" and not init_path
    # Normalization is a property of the architecture's expected input, not of
    # whether we happen to download ImageNet weights. Warm-started runs still
    # need ImageNet normalization to match the checkpoint they start from.
    imagenet_norm = bool(cfg.get("imagenet_norm", cfg["model"] != "custom_cnn"))
    cfg["imagenet_norm"] = imagenet_norm
    train_ds = LeafDataset(train_df, cfg["img_size"], True, imagenet_norm)
    val_ds = LeafDataset(val_df, cfg["img_size"], False, imagenet_norm)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    print(
        f"Steps/epoch: {len(train_loader)} train + {len(val_loader)} val "
        f"(batch size {cfg['batch_size']})"
    )

    model = build_model(cfg["model"], cfg["num_classes"], pretrained).to(device)

    if init_path:
        init_file = ROOT / init_path
        if not init_file.exists():
            raise SystemExit(f"init checkpoint not found: {init_file}")
        init_ckpt = torch.load(init_file, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["model_state_dict"], strict=True)
        print(f"Warm-start: {init_path} (epoch {init_ckpt.get('epoch')}, "
              f"val_loss {init_ckpt.get('val_loss', float('nan')):.4f})")

    if cfg.get("class_weights", False):
        counts = train_df["class_idx"].value_counts().sort_index().to_numpy()
        weights = len(train_df) / (len(counts) * counts)
        class_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        print("Class weights:", {int(i): round(float(w), 3) for i, w in enumerate(weights)})
    else:
        class_weight = None
    label_smoothing = float(cfg.get("label_smoothing", 0.0))
    print(f"Loss: CrossEntropyLoss | class_weights={class_weight is not None} | label_smoothing={label_smoothing}")
    criterion = nn.CrossEntropyLoss(weight=class_weight, label_smoothing=label_smoothing)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg['model']} | trainable params: {n_params:,}")

    run_name = cfg.get("run_name") or f"{cfg['model']}_torch_{time.strftime('%Y%m%d_%H%M%S')}"
    if args.run_suffix:
        run_name = f"{run_name}_{args.run_suffix}"
    cfg["run_name"] = run_name
    out_dir = ROOT / cfg.get("output_dir", "experiments/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({**cfg, "framework": "pytorch"}, indent=2), encoding="utf-8")

    history = []
    best_loss = float("inf")
    best_epoch = -1
    stale = 0

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        running_loss, running_correct, seen = 0.0, 0, 0
        train_bar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{cfg['epochs']} train", leave=False)
        for images, labels in train_bar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            seen += labels.size(0)
            train_bar.set_postfix(
                loss=f"{running_loss / seen:.4f}",
                acc=f"{running_correct / seen:.4f}",
            )
        train_loss = running_loss / max(seen, 1)
        train_acc = running_correct / max(seen, 1)

        model.eval()
        val_loss, val_correct, val_seen = 0.0, 0, 0
        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Epoch {epoch:02d}/{cfg['epochs']} val  ", leave=False)
            for images, labels in val_bar:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                val_loss += loss.item() * labels.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_seen += labels.size(0)
                val_bar.set_postfix(
                    loss=f"{val_loss / val_seen:.4f}",
                    acc=f"{val_correct / val_seen:.4f}",
                )
        val_loss /= max(val_seen, 1)
        val_acc = val_correct / max(val_seen, 1)
        scheduler.step(val_loss)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{cfg['epochs']} | "
            f"loss {train_loss:.4f} acc {train_acc:.4f} | "
            f"val_loss {val_loss:.4f} val_acc {val_acc:.4f} | lr {row['lr']:.2e}"
        )

        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "config": cfg,
                    "class_map": CLASS_MAP,
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                out_dir / "best.pt",
            )
        else:
            stale += 1
            if stale >= cfg["patience"]:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch})")
                break

    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "class_map": CLASS_MAP}, out_dir / "last.pt")
    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with (out_dir / "final_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["best_epoch", best_epoch])
        w.writerow(["best_val_loss", best_loss])
        w.writerow(["best_val_accuracy", max(h["val_accuracy"] for h in history)])
        w.writerow(["trainable_params", n_params])
    print(f"Saved run to {out_dir}")


if __name__ == "__main__":
    main()
