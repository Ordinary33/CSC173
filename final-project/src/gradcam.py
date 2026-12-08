from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models import create_model
from preprocessing import IMAGENET_MEAN, IMAGENET_STD


def normalize_tensor(img_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Converts HWC uint8 RGB image to normalized (1, 3, H, W) float tensor."""
    arr = img_uint8.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0).float()
    return tensor.to(device)


def get_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Selects the final convolutional feature layer for Grad-CAM."""
    arch = arch.lower()
    if arch == "cnn":
        # Hook the final Conv2d layer (before BatchNorm2d and inplace ReLU)
        return model.features[-3]
    if arch == "resnet18":
        return model.layer4[-1]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


class GradCAM:
    """Hook-based Grad-CAM generator for CustomMalwareCNN and ResNet-18."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        self._fwd_handle.remove()
        self._bwd_handle.remove()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Returns:
          - cam: (H, W) float32 heatmap normalized to [0, 1]
          - target_cls: predicted or requested class index
          - probs: (num_classes,) softmax probability array
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        target_cls = int(logits.argmax(dim=1).item()) if class_idx is None else int(class_idx)

        score = logits[0, target_cls]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        # Global-average-pool gradients over spatial dimensions -> (C,)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()

        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        return cam.astype(np.float32), target_cls, probs


def overlay_heatmap(img_uint8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blends a JET colormap Grad-CAM heatmap over an RGB uint8 image."""
    heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * img_uint8.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_spatial_zone_energy(cam: np.ndarray) -> Dict[str, float]:
    """
    Mode 1 Attribution (PNG or Raw Binary):
    Computes normalized Grad-CAM energy share across relative vertical byte zones:
      - Header [0% - 15%]: File/PE/ELF headers & import tables
      - Body   [15% - 80%]: Primary code/data payload (.text / .rdata / .data)
      - Tail   [80% - 100%]: Trailing resources / appended overlay padding
    """
    total = float(cam.sum())
    if total <= 1e-8:
        return {"Header (0-15%)": 0.0, "Body (15-80%)": 0.0, "Tail / Overlay (80-100%)": 0.0}

    h = cam.shape[0]
    h_end = max(1, int(round(h * 0.15)))
    b_end = max(h_end + 1, int(round(h * 0.80)))

    header_e = float(cam[:h_end, :].sum()) / total * 100.0
    body_e = float(cam[h_end:b_end, :].sum()) / total * 100.0
    tail_e = float(cam[b_end:, :].sum()) / total * 100.0

    return {
        "Header (0-15%)": round(header_e, 1),
        "Body (15-80%)": round(body_e, 1),
        "Tail / Overlay (80-100%)": round(tail_e, 1),
    }


def compute_section_attribution(
    cam: np.ndarray,
    sections: List[Dict],
    total_bytes: int,
) -> List[Dict]:
    """
    Mode 2 Attribution (Raw .exe/.dll/.elf uploads):
    Maps parsed PE/ELF byte offset ranges onto normalized Grad-CAM rows to rank
    which executable sections drove the model's prediction.
    """
    if not sections or total_bytes <= 0:
        return []

    total_cam = float(cam.sum())
    if total_cam <= 1e-8:
        return []

    h = cam.shape[0]
    row_energy = cam.sum(axis=1)  # (H,)
    results = []

    for sec in sections:
        r0 = int(np.clip(np.floor((sec["start_offset"] / total_bytes) * h), 0, h - 1))
        r1 = int(np.clip(np.ceil((sec["end_offset"] / total_bytes) * h), r0 + 1, h))
        share = float(row_energy[r0:r1].sum()) / total_cam * 100.0
        results.append(
            {
                "Section": sec["name"],
                "Offset Range": f"0x{sec['start_offset']:X} - 0x{sec['end_offset']:X}",
                "Entropy": sec["entropy"],
                "Grad-CAM Share (%)": round(share, 1),
            }
        )

    results.sort(key=lambda d: d["Grad-CAM Share (%)"], reverse=True)
    return results


def extract_top_markov_transitions(
    cam: np.ndarray,
    markov_rgb: np.ndarray,
    top_k: int = 5,
) -> List[Dict]:
    """
    Identifies the top-k (b_t -> b_{t+k}) byte transition coordinates (0x00..0xFF)
    with the highest Grad-CAM activation weighted by observed transition intensity.
    """
    # Weight Grad-CAM attention by presence of actual byte transitions
    intensity = markov_rgb.max(axis=2).astype(np.float32) / 255.0
    weighted = cam * (0.25 + 0.75 * intensity)

    flat_indices = np.argsort(weighted.ravel())[::-1][:top_k]
    rows, cols = np.unravel_index(flat_indices, weighted.shape)

    transitions = []
    for r, c in zip(rows, cols):
        ch_vals = markov_rgb[r, c]
        dominant_lag = ["1-step (8-bit)", "2-step (16-bit)", "4-step (32-bit)"][int(np.argmax(ch_vals))]
        transitions.append(
            {
                "Byte Transition": f"0x{r:02X} -> 0x{c:02X}",
                "Decimal": f"({r}, {c})",
                "Dominant Scale": dominant_lag,
                "CAM Attention": round(float(cam[r, c]), 3),
            }
        )
    return transitions


def load_checkpoint_model(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict]:
    """Loads a saved checkpoint dictionary and initializes the matching architecture."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = create_model(ckpt["arch"], num_classes=ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    model.to(device).eval()
    return model, ckpt