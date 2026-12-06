import argparse
import json
import time
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import create_model
from preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    apply_obfuscation,
    to_markov_image,
    to_spatial_image,
)


def precompute_markov_cache(df: pd.DataFrame, cache_dir: Path) -> pd.Series:
    """Pre-computes 256x256x3 Markov PNGs once so multi-epoch training is fast."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_paths = []
    for row in tqdm(df.itertuples(), total=len(df), desc="Caching Markov matrices"):
        out_path = cache_dir / f"{row.sha256}.png"
        if not out_path.exists():
            with Image.open(row.image_path) as im:
                raw_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            markov_rgb = to_markov_image(raw_rgb)
            Image.fromarray(markov_rgb).save(out_path)
        cached_paths.append(str(out_path))
    return pd.Series(cached_paths, index=df.index)


class MaleVisDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        branch: str = "spatial",
        is_train: bool = False,
        use_cached_markov: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.branch = branch
        self.is_train = is_train
        self.use_cached_markov = use_cached_markov

    def __len__(self) -> int:
        return len(self.df)

    def _normalize(self, img_uint8: np.ndarray) -> torch.Tensor:
        arr = img_uint8.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        # HWC -> CHW
        return torch.from_numpy(np.transpose(arr, (2, 0, 1))).float()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        label = int(row["class_id"])

        # Fast path: load pre-cached Markov image when no random augmentation is triggered
        if self.branch == "markov" and self.use_cached_markov and not self.is_train:
            with Image.open(row["markov_path"]) as im:
                feat_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            return self._normalize(feat_rgb), label

        with Image.open(row["image_path"]) as im:
            raw_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        # Binary-valid training augmentations (no horizontal flips or rotations)
        if self.is_train:
            rng = np.random.default_rng()
            apply_nop = bool(rng.random() < 0.35)
            pad_pct = int(rng.integers(5, 21)) if rng.random() < 0.30 else 0
            if apply_nop or pad_pct > 0:
                raw_rgb = apply_obfuscation(
                    raw_rgb,
                    pad_pct=pad_pct,
                    nop_mask=apply_nop,
                    seed=int(rng.integers(0, 1_000_000)),
                )
            elif self.branch == "markov" and self.use_cached_markov:
                with Image.open(row["markov_path"]) as im:
                    feat_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
                return self._normalize(feat_rgb), label

        if self.branch == "spatial":
            feat_rgb = to_spatial_image(raw_rgb, size=224)
        elif self.branch == "markov":
            feat_rgb = to_markov_image(raw_rgb)
        else:
            raise ValueError(f"Unknown branch: {self.branch}")

        return self._normalize(feat_rgb), label


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    macro_f1 = f1_score(
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        average="macro",
    )
    return avg_loss, float(macro_f1)


def plot_all_curves(artifacts_dir: Path, images_dir: Path) -> None:
    """Combines all available *_history.csv files into loss_curve.png and f1_curve.png."""
    history_files = sorted(artifacts_dir.glob("*_history.csv"))
    if not history_files:
        return

    images_dir.mkdir(parents=True, exist_ok=True)

    # 1. Loss Curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for hf in history_files:
        run_name = hf.stem.replace("_history", "")
        hdf = pd.read_csv(hf)
        ax.plot(hdf["epoch"], hdf["val_loss"], marker="o", markersize=3, label=f"{run_name} (val)")
    ax.set_title("Validation Cross-Entropy Loss Across Models")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(images_dir / "loss_curve.png", dpi=180)
    plt.close(fig)

    # 2. Macro-F1 Curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for hf in history_files:
        run_name = hf.stem.replace("_history", "")
        hdf = pd.read_csv(hf)
        ax.plot(hdf["epoch"], hdf["val_macro_f1"], marker="o", markersize=3, label=f"{run_name} (val)")
    ax.set_title("Validation Macro-F1 Across Models")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(images_dir / "f1_curve.png", dpi=180)
    plt.close(fig)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training [{args.branch} + {args.arch}] on device: {device}")

    df = pd.read_csv(args.metadata_csv)
    classes = (
        df[["class_id", "class_name"]]
        .drop_duplicates()
        .sort_values("class_id")["class_name"]
        .tolist()
    )
    num_classes = len(classes)

    use_cached_markov = False
    if args.branch == "markov" and args.cache_dir is not None:
        df["markov_path"] = precompute_markov_cache(df, args.cache_dir)
        use_cached_markov = True

    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]

    train_ds = MaleVisDataset(train_df, branch=args.branch, is_train=True, use_cached_markov=use_cached_markov)
    val_ds = MaleVisDataset(val_df, branch=args.branch, is_train=False, use_cached_markov=use_cached_markov)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True
    )

    model = create_model(args.arch, num_classes=num_classes, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    run_tag = f"{args.branch}_{args.arch}"
    ckpt_path = args.artifacts_dir / f"{run_tag}_best.pt"
    hist_path = args.artifacts_dir / f"{run_tag}_history.csv"

    best_val_f1 = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        train_preds, train_targets = [], []

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * x.size(0)
            train_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
            train_targets.append(y.cpu().numpy())

        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        train_f1 = float(f1_score(np.concatenate(train_targets), np.concatenate(train_preds), average="macro"))
        val_loss, val_f1 = evaluate_epoch(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f}, F1: {val_f1:.4f}"
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_macro_f1": val_f1,
            }
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(
                {
                    "arch": args.arch,
                    "branch": args.branch,
                    "num_classes": num_classes,
                    "classes": classes,
                    "val_macro_f1": best_val_f1,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )

    pd.DataFrame(history).to_csv(hist_path, index=False)
    (args.artifacts_dir / "classes.json").write_text(json.dumps(classes, indent=2))
    plot_all_curves(args.artifacts_dir, args.images_dir)
    print(f"\nFinished {run_tag}! Best Val Macro-F1: {best_val_f1:.4f} -> Saved to {ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=Path, default=Path("artifacts/metadata.csv"))
    parser.add_argument("--branch", type=str, required=True, choices=["spatial", "markov"])
    parser.add_argument("--arch", type=str, required=True, choices=["cnn", "resnet18"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--cache_dir", type=Path, default=None, help="Optional disk cache for Markov PNGs")
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--images_dir", type=Path, default=Path("images"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)