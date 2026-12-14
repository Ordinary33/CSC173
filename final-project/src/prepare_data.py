import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


def hash_image_pixels(img_path: Path) -> str:
    with Image.open(img_path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def build_metadata(data_dir: Path, output_csv: Path, seed: int = 42) -> None:
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"

    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Expected 'train' and 'val' subdirectories inside {data_dir}"
        )

    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    print(f"Found {len(classes)} classes: {classes}")

    records = []
    seen_hashes = set()
    duplicates_dropped = 0

    for orig_split, split_path in [("train", train_dir), ("val_pool", val_dir)]:
        image_files = sorted(split_path.rglob("*.png"))
        for img_path in tqdm(image_files, desc=f"Hashing {orig_split}"):
            cls_name = img_path.parent.name
            if cls_name not in class_to_idx:
                continue

            img_hash = hash_image_pixels(img_path)
            if img_hash in seen_hashes:
                duplicates_dropped += 1
                continue
            seen_hashes.add(img_hash)

            records.append(
                {
                    "image_path": str(img_path.resolve()),
                    "sha256": img_hash,
                    "class_name": cls_name,
                    "class_id": class_to_idx[cls_name],
                    "orig_split": orig_split,
                }
            )

    df = pd.DataFrame(records)
    print(f"Unique images kept: {len(df)} | Exact duplicates removed: {duplicates_dropped}")

    train_df = df[df["orig_split"] == "train"].copy()
    train_df["split"] = "train"

    val_pool_df = df[df["orig_split"] == "val_pool"].copy()
    val_df, test_df = train_test_split(
        val_pool_df,
        test_size=0.50,
        stratify=val_pool_df["class_id"],
        random_state=seed,
    )
    val_df = val_df.copy()
    test_df = test_df.copy()
    val_df["split"] = "val"
    test_df["split"] = "test"

    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    final_df.drop(columns=["orig_split"], inplace=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_csv, index=False)

    print("\n--- Final Split Summary ---")
    print(final_df["split"].value_counts())
    print(f"\nSaved metadata to: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to MaleVis 300x300 root")
    parser.add_argument("--output_csv", type=Path, default=Path("artifacts/metadata.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_metadata(args.data_dir, args.output_csv, args.seed)