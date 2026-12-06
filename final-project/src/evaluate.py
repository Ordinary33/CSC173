import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score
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


class EvalMaleVisDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        branch: str,
        pad_pct: int = 0,
        nop_mask: bool = False,
        seed: int = 42,
    ):
        self.df = df.reset_index(drop=True)
        self.branch = branch
        self.pad_pct = pad_pct
        self.nop_mask = nop_mask
        self.seed = seed

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        label = int(row["class_id"])

        with Image.open(row["image_path"]) as im:
            raw_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        if self.pad_pct > 0 or self.nop_mask:
            raw_rgb = apply_obfuscation(
                raw_rgb,
                pad_pct=self.pad_pct,
                nop_mask=self.nop_mask,
                seed=self.seed + idx,
            )

        if self.branch == "spatial":
            feat_rgb = to_spatial_image(raw_rgb, size=224)
        elif self.branch == "markov":
            feat_rgb = to_markov_image(raw_rgb)
        else:
            raise ValueError(f"Unknown branch: {self.branch}")

        arr = feat_rgb.astype(np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).float()
        return tensor, label


@torch.no_grad()
def run_scenario(
    model: torch.nn.Module,
    df: pd.DataFrame,
    branch: str,
    benign_id: int,
    device: torch.device,
    batch_size: int = 64,
    workers: int = 2,
    pad_pct: int = 0,
    nop_mask: bool = False,
) -> Dict:
    ds = EvalMaleVisDataset(df, branch=branch, pad_pct=pad_pct, nop_mask=nop_mask)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)

    model.eval()
    preds, targets = [], []
    total_infer_sec = 0.0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        total_infer_sec += time.perf_counter() - t0

        preds.append(logits.argmax(dim=1).cpu().numpy())
        targets.append(y.numpy())

    y_pred = np.concatenate(preds)
    y_true = np.concatenate(targets)

    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted"))

    # Benign False Positive Rate: benign ('Other') samples misclassified as malware
    benign_mask = y_true == benign_id
    if benign_mask.sum() > 0:
        benign_fpr = float((y_pred[benign_mask] != benign_id).mean())
    else:
        benign_fpr = 0.0

    latency_ms = (total_infer_sec / len(ds)) * 1000.0
    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "benign_fpr": benign_fpr,
        "latency_ms": latency_ms,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    title: str,
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        xticklabels=classes,
        yticklabels=classes,
        cmap="Blues",
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_robustness_chart(results_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=results_df,
        x="scenario",
        y="macro_f1",
        hue="model_name",
        ax=ax,
    )
    ax.set_title("Clean vs. Adversarial Obfuscation Macro-F1 Benchmark", fontweight="bold")
    ax.set_xlabel("Evaluation Condition")
    ax.set_ylabel("Test Macro-F1 Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Model Variant", loc="lower left")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(args.metadata_csv)
    test_df = df[df["split"] == "test"].copy()

    classes = (
        df[["class_id", "class_name"]]
        .drop_duplicates()
        .sort_values("class_id")["class_name"]
        .tolist()
    )
    benign_id = classes.index("Other") if "Other" in classes else 0

    scenarios = [
        ("Clean", 0, False),
        ("Overlay +25%", 25, False),
        ("Overlay +50%", 50, False),
        ("NOP Mask 10%", 0, True),
    ]

    ckpt_files = sorted(args.artifacts_dir.glob("*_best.pt"))
    if not ckpt_files:
        raise FileNotFoundError(f"No *_best.pt checkpoints found in {args.artifacts_dir}")

    all_rows = []
    for ckpt_path in ckpt_files:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        arch = ckpt["arch"]
        branch = ckpt["branch"]
        model_name = f"{branch}_{arch}"

        model = create_model(arch, num_classes=ckpt["num_classes"], pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"\n=== Evaluating {model_name} ===")

        clean_f1 = None
        for scen_name, pad_pct, nop_mask in scenarios:
            res = run_scenario(
                model=model,
                df=test_df,
                branch=branch,
                benign_id=benign_id,
                device=device,
                batch_size=args.batch_size,
                workers=args.workers,
                pad_pct=pad_pct,
                nop_mask=nop_mask,
            )
            if scen_name == "Clean":
                clean_f1 = res["macro_f1"]
                if arch == "resnet18":
                    save_confusion_matrix(
                        res["y_true"],
                        res["y_pred"],
                        classes,
                        title=f"Normalized Confusion Matrix — {model_name} (Test Clean)",
                        out_path=args.images_dir / f"cm_{model_name}.png",
                    )

            retention = (res["macro_f1"] / clean_f1 * 100.0) if clean_f1 else 100.0
            print(
                f"  {scen_name:<14} | Macro-F1: {res['macro_f1']:.4f} "
                f"({retention:5.1f}% ret) | Benign FPR: {res['benign_fpr']:.4f} | "
                f"Latency: {res['latency_ms']:.2f} ms"
            )
            all_rows.append(
                {
                    "model_name": model_name,
                    "branch": branch,
                    "arch": arch,
                    "scenario": scen_name,
                    "macro_f1": round(res["macro_f1"], 4),
                    "weighted_f1": round(res["weighted_f1"], 4),
                    "f1_retention_pct": round(retention, 2),
                    "benign_fpr": round(res["benign_fpr"], 4),
                    "latency_ms": round(res["latency_ms"], 3),
                }
            )

    results_df = pd.DataFrame(all_rows)
    out_csv = args.artifacts_dir / "benchmark_results.csv"
    results_df.to_csv(out_csv, index=False)
    plot_robustness_chart(results_df, args.images_dir / "obfuscation_robustness.png")
    print(f"\nSaved full benchmark results to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=Path, default=Path("artifacts/metadata.csv"))
    parser.add_argument("--artifacts_dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--images_dir", type=Path, default=Path("images"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    main(args)