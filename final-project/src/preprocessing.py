import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import entropy as scipy_entropy

try:
    import pefile
except ImportError:
    pefile = None

try:
    from elftools.elf.elffile import ELFFile
except ImportError:
    ELFFile = None


# ImageNet normalization constants for ResNet-18 compatibility
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def compute_shannon_entropy(byte_arr: np.ndarray) -> float:
    """Computes Shannon entropy (0.0 to 8.0 bits/byte) of a 1D uint8 byte array."""
    if byte_arr.size == 0:
        return 0.0
    counts = np.bincount(byte_arr.ravel(), minlength=256)
    probs = counts[counts > 0] / byte_arr.size
    return float(scipy_entropy(probs, base=2))


def apply_obfuscation(
    img_rgb: np.ndarray,
    pad_pct: int = 0,
    nop_mask: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulates static binary evasion directly on an RGB byte-plot array (H, W, 3):
      - nop_mask: overwrites ~10% of pixels with x86 NOP opcode (0x90 = 144).
      - pad_pct: appends extra trailing rows (high-entropy overlay bytes) to the bottom.
    """
    rng = np.random.default_rng(seed)
    out = img_rgb.copy()
    h, w, c = out.shape

    if nop_mask:
        target_pixels = int(h * w * 0.10)
        masked = 0
        while masked < target_pixels:
            bh = int(rng.integers(8, 20))
            bw = int(rng.integers(8, 20))
            y = int(rng.integers(0, max(1, h - bh)))
            x = int(rng.integers(0, max(1, w - bw)))
            out[y : y + bh, x : x + bw, :] = 144  # 0x90 NOP
            masked += bh * bw

    if pad_pct > 0:
        extra_rows = int(h * (pad_pct / 100.0))
        if extra_rows > 0:
            overlay = rng.integers(0, 256, size=(extra_rows, w, c), dtype=np.uint8)
            out = np.vstack([out, overlay])

    return out


def to_spatial_image(img_rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Branch A: Resizes RGB byte-plot cleanly to (size, size, 3) uint8."""
    interp = cv2.INTER_AREA if img_rgb.shape[0] >= size else cv2.INTER_LINEAR
    return cv2.resize(img_rgb, (size, size), interpolation=interp)


def _transition_channel(byte_stream: np.ndarray, step: int) -> np.ndarray:
    """Builds a single 256x256 log-scaled transition probability matrix for lag `step`."""
    mat = np.zeros((256, 256), dtype=np.float32)
    if byte_stream.size > step:
        src = byte_stream[:-step]
        dst = byte_stream[step:]
        np.add.at(mat, (src, dst), 1.0)

    row_sums = mat.sum(axis=1, keepdims=True)
    probs = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)
    scaled = np.log1p(probs * 255.0) / np.log1p(255.0) * 255.0
    return scaled.astype(np.uint8)


def to_markov_image(img_rgb: np.ndarray) -> np.ndarray:
    """
    Branch B: Flattens RGB byte-plot in C-order and constructs a size-invariant
    256x256x3 Multi-Scale Markov transition image:
      - Channel 0 (R): 1-step adjacent transitions (b_t -> b_{t+1})
      - Channel 1 (G): 2-step skip-bigram transitions (b_t -> b_{t+2})
      - Channel 2 (B): 4-step skip-bigram transitions (b_t -> b_{t+4})
    """
    byte_stream = np.ascontiguousarray(img_rgb, dtype=np.uint8).ravel()
    ch0 = _transition_channel(byte_stream, step=1)
    ch1 = _transition_channel(byte_stream, step=2)
    ch2 = _transition_channel(byte_stream, step=4)
    return np.stack([ch0, ch1, ch2], axis=-1)


def binary_to_rgb_byteplot(raw_bytes: bytes, target_size: int = 300) -> Tuple[np.ndarray, int]:
    """
    Converts raw un-executed binary bytes (.exe / .elf) into a MaleVis-compatible
    RGB byte-plot array (H, W, 3) before resizing, returning (img_rgb, row_width_bytes).
    """
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    n = arr.size
    if n == 0:
        return np.zeros((target_size, target_size, 3), dtype=np.uint8), target_size * 3

    # Pad to a multiple of 3 bytes so each pixel holds 3 consecutive bytes (R, G, B)
    rem = n % 3
    if rem != 0:
        arr = np.pad(arr, (0, 3 - rem), mode="constant", constant_values=0)

    num_pixels = arr.size // 3
    # Nataraj-style dynamic width heuristic in pixels
    if num_pixels < 10_000:
        width = 64
    elif num_pixels < 30_000:
        width = 128
    elif num_pixels < 100_000:
        width = 256
    elif num_pixels < 300_000:
        width = 300
    else:
        width = 512

    height = math.ceil(num_pixels / width)
    padded_pixels = height * width
    arr = np.pad(arr, (0, padded_pixels * 3 - arr.size), mode="constant", constant_values=0)
    img_rgb = arr.reshape((height, width, 3))
    return img_rgb, width * 3


def parse_binary_sections(raw_bytes: bytes) -> List[Dict]:
    """
    Extracts section names, raw file byte offset ranges, and Shannon entropy
    for Windows PE (.exe/.dll) or Linux ELF (.elf) binaries.
    """
    sections = []
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)

    # Windows PE Check ('MZ')
    if raw_bytes[:2] == b"MZ" and pefile is not None:
        try:
            pe = pefile.PE(data=raw_bytes, fast_load=True)
            for sec in pe.sections:
                name = sec.Name.decode("utf-8", errors="ignore").strip("\x00") or "unnamed"
                start = int(sec.PointerToRawData)
                size = int(sec.SizeOfRawData)
                end = min(len(arr), start + size)
                ent = compute_shannon_entropy(arr[start:end]) if end > start else 0.0
                sections.append(
                    {
                        "name": name,
                        "start_offset": start,
                        "end_offset": end,
                        "entropy": round(ent, 3),
                    }
                )
            return sections
        except Exception:
            pass

    # Linux ELF Check ('\x7fELF')
    if raw_bytes[:4] == b"\x7fELF" and ELFFile is not None:
        import io

        try:
            elf = ELFFile(io.BytesIO(raw_bytes))
            for sec in elf.iter_sections():
                start = int(sec["sh_offset"])
                size = int(sec["sh_size"])
                end = min(len(arr), start + size)
                if size > 0 and end > start:
                    ent = compute_shannon_entropy(arr[start:end])
                    sections.append(
                        {
                            "name": sec.name or "unnamed",
                            "start_offset": start,
                            "end_offset": end,
                            "entropy": round(ent, 3),
                        }
                    )
            return sections
        except Exception:
            pass

    return sections


def generate_dataset_preview(
    metadata_csv: Path,
    output_path: Path,
    num_classes: int = 4,
    seed: int = 42,
) -> None:
    """
    Generates a side-by-side visual comparison grid (Spatial Byte-Plot vs.
    Multi-Scale Markov Matrix) across sample MaleVis classes for progress.md.
    """
    import matplotlib.pyplot as plt

    df = pd.read_csv(metadata_csv)
    rng = np.random.default_rng(seed)

    # Pick Benign ('Other') plus 3 malware families if available
    all_classes = sorted(df["class_name"].unique())
    selected = ["Other"] if "Other" in all_classes else []
    others = [c for c in all_classes if c not in selected]
    selected += list(rng.choice(others, size=min(num_classes - len(selected), len(others)), replace=False))

    fig, axes = plt.subplots(2, len(selected), figsize=(3.6 * len(selected), 6.8))
    for col, cls_name in enumerate(selected):
        sample_row = df[df["class_name"] == cls_name].iloc[0]
        with Image.open(sample_row["image_path"]) as im:
            raw_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)

        spatial = to_spatial_image(raw_rgb, size=224)
        markov = to_markov_image(raw_rgb)

        axes[0, col].imshow(spatial)
        axes[0, col].set_title(f"{cls_name}\n(Spatial 224x224)", fontsize=10, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(markov)
        axes[1, col].set_title(f"{cls_name}\n(Markov 256x256x3)", fontsize=10)
        axes[1, col].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved dataset preview grid to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata_csv", type=Path, default=Path("artifacts/metadata.csv"))
    parser.add_argument("--preview_out", type=Path, default=Path("images/dataset_sample.png"))
    args = parser.parse_args()
    generate_dataset_preview(args.metadata_csv, args.preview_out)