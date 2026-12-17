# Obfuscation-Aware Malware Classification with Spatial Byte-Plots and Markov Transition Images
**CSC173 Intelligent Systems Final Project**  
*Mindanao State University - Iligan Institute of Technology*  
**Student:** Husnie R. Baddie, 2023-0348  
**Semester:** AY 2026-2027 Sem 1  
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org) [![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange)](https://pytorch.org) [![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)](https://streamlit.io)

## Abstract
Static malware visualization converts raw executable binaries into two-dimensional images so convolutional neural networks (CNNs) can classify malware families without executing potentially destructive payloads. However, standard spatial byte-plot classifiers rely on rigid physical section layouts and are vulnerable to simple static evasion techniques—such as appending high-entropy dead-byte overlay padding—that distort aspect ratios and shift section boundaries. In this project, we systematically evaluate two complementary binary-to-image representations on the 26-class MaleVis dataset (`13,746` SHA-256 deduplicated images across 25 malware families and 1 benign `Other` class): **Branch A (Spatial Byte-Plots, `224×224×3`)** and **Branch B (Multi-Scale Markov Transition Matrices, `256×256×3` encoding 1-step, 2-step, and 4-step byte transition probabilities)**. Across both a lightweight 4-block Custom CNN baseline and fine-tuned ResNet-18 backbones, our experiments reveal a distinct accuracy-versus-robustness crossover: `spatial_resnet18` achieves the highest clean Macro-F1 (**0.9260**) at **1.03 ms** inference latency, but degrades to **0.7730** (**83.5%** retention) under **+50% appended overlay padding**. Conversely, `markov_resnet18` achieves **0.9013** clean Macro-F1 and retains **98.9%** of its performance (**0.8918**) under +50% overlay injection, while both models maintain **99.7%–100.1%** retention under 10% `NOP` (`0x90`) masking. Finally, we deploy an interactive Streamlit triage dashboard featuring real-time adversarial obfuscation controls and Dual-Mode Grad-CAM attribution.

## Table of Contents
- [Introduction](#introduction)
- [Related Work](#related-work)
- [Methodology](#methodology)
- [Experiments & Results](#experiments--results)
- [Presentation](#presentation)
- [Demo](#demo)
- [Discussion](#discussion)
- [Ethical Considerations](#ethical-considerations)
- [Conclusion](#conclusion)
- [Installation](#installation)
- [References](#references)

## Introduction
### Problem Statement
Signature-based antivirus engines struggle to keep pace with polymorphic malware variants, while dynamic sandboxing is computationally expensive and vulnerable to anti-VM evasion. Malware visualization bridges this gap by mapping raw binary byte streams into 2D images for fast computer vision classification. However, in real-world security operations, adversaries routinely inject dead-code `NOP` sleds (`0x90`) or append arbitrary high-entropy overlay bytes to the tail of an executable to alter its file hash and spatial geometry without changing runtime behavior. Understanding how spatial versus statistical byte representations respond to these evasions—and explaining *where* models focus their attention—is essential for reliable static triage.

### Objectives
- **Build a Leak-Free Dual-Branch Pipeline:** Deduplicate the MaleVis dataset via SHA-256 pixel hashing and implement both Spatial Byte-Plot (`224×224×3`) and Multi-Scale Markov Transition (`256×256×3`) feature extractors.
- **Quantify Evasion Robustness:** Benchmark Custom CNN and fine-tuned ResNet-18 models across clean samples, +25% and +50% appended overlay padding, and 10% x86 `NOP` (`0x90`) block masking.
- **Deliver Explainable Triage Tooling:** Deploy a Streamlit dashboard with Dual-Mode Grad-CAM attribution (relative byte-zone energy / PE-ELF section mapping for Spatial inputs, and top `(0xXX -> 0xYY)` byte-transition coordinates for Markov inputs).

![Dataset Sample](images/dataset_sample.png)

## Related Work
- **Malware Images (Nataraj et al., 2011) [1]:** Pioneered converting raw binary byte streams into 2D grayscale textures for `k`-NN visual classification, inspiring modern deep CNN byte-plot pipelines.
- **MaleVis RGB Byte-Plot Benchmark (Bozkir et al., 2019) [2]:** Introduced the 26-class RGB byte-plot dataset (`300×300`), demonstrating that pretrained ImageNet backbones effectively capture PE structural textures.
- **Deep Residual Learning (He et al., 2016) [3] & Grad-CAM (Selvaraju et al., 2017) [4]:** Enabled high-capacity feature extraction and visual attribution of convolutional activations.
- **Research Gap Addressed:** Prior byte-plot studies rarely stress-test classifiers against structural overlay padding or compare spatial layouts against order-invariant multi-scale Markov transition tensors under identical training regimes.

## Methodology
### Dataset
- **Source:** MaleVis (`300×300` RGB byte-plots) spanning **26 classes** — 25 malware families (`Adposhel`, `Agent`, `Allaple`, `Amonetize`, `Androm`, `Autorun`, `BrowseFox`, `Dinwod`, `Elex`, `Expiro`, `Fasong`, `HackKMS`, `Hlux`, `Injector`, `InstallCore`, `MultiPlug`, `Neoreklami`, `Neshta`, `Regrun`, `Sality`, `Snarasite`, `Stantinko`, `VBA`, `VBKrypt`, `Vilsel`) and 1 legitimate/benign class (`Other`).
- **Deduplication & Split:** `13,746` unique PNGs verified via SHA-256 raw pixel-array hashing—retaining the balanced official `train` split (`8,814` images; ~350 per class) and splitting `val` via a stratified 50/50 split into Validation (`2,466`) and held-out Test (`2,466`).
- **Domain-Valid Preprocessing:** Geometric flips and rotations are excluded because they destroy binary address semantics. Instead, training applies random x86 `NOP` (`0x90`) patch masking (`p = 0.35`) and simulated trailing overlay padding (`5%–20%`, `p = 0.30`).

### Architecture
- **Branch A (`Spatial`):** Resizes the RGB byte-plot to `224×224×3` with ImageNet channel normalization to preserve macroscopic PE/ELF section geometry.
- **Branch B (`Multi-Scale Markov`):** Flattens the RGB byte stream in C-order (`270,000` bytes) and computes three row-normalized `256×256` transition probability matrices with `log1p` scaling: **Channel R** (`1-step` lag `b[t] → b[t+1]`), **Channel G** (`2-step` lag `b[t] → b[t+2]`), and **Channel B** (`4-step` lag `b[t] → b[t+4]`).
- **Backbones:** (1) `CustomMalwareCNN` (4 `Conv-BN-ReLU` blocks `[32, 64, 128, 256]` + AdaptiveAvgPool + Dropout `0.3`), and (2) `ResNet-18` (ImageNet-pretrained with `conv1–layer2` frozen and `layer3`, `layer4`, `fc` fine-tuned).

| Parameter | Value |
|-----------|-------|
| Batch Size | 32 (ResNet-18) / 64 (CNN) |
| Learning Rate | `3e-4` (Cosine Annealing) |
| Epochs | 12 |
| Optimizer | AdamW (`weight_decay=1e-4`) |
| Loss Function | Cross-Entropy Loss (AMP Mixed Precision) |

### Training Code Snippet
    # From src/train.py & src/preprocessing.py
    model = create_model(args.arch, num_classes=26, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=3e-4,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)

    # Dual-branch feature extraction
    spatial_rgb = to_spatial_image(raw_rgb, size=224)   # Branch A: 224x224x3
    markov_rgb = to_markov_image(raw_rgb)              # Branch B: 256x256x3 (lags 1, 2, 4)

## Experiments & Results
### Metrics
Evaluated on the held-out Test split (`2,466` samples) across four conditions: **Clean**, **Overlay +25%**, **Overlay +50%**, and **NOP Mask 10%** (`artifacts/benchmark_results.csv`):

| Model | Clean Macro-F1 | Overlay +25% F1 (Ret.) | Overlay +50% F1 (Ret.) | NOP Mask 10% F1 (Ret.) | Clean Benign FPR | Inference Latency |
|-------|:--------------:|:----------------------:|:----------------------:|:----------------------:|:----------------:|:-----------------:|
| `spatial_cnn` | 0.8509 | 0.8355 (98.2%) | 0.8205 (96.4%) | 0.8475 (99.6%) | 0.4454 | **0.74 ms** |
| `markov_cnn` | 0.8025 | 0.7590 (94.6%) | 0.5276 (65.7%) | 0.8027 (100.0%) | 0.4809 | 2.56 ms |
| **`spatial_resnet18`** | **0.9260** | **0.9238 (99.8%)** | 0.7730 (83.5%) | **0.9235 (99.7%)** | **0.3484** | 1.03 ms |
| **`markov_resnet18`** | 0.9013 | 0.8990 (99.7%) | **0.8918 (98.9%)** | 0.9025 (100.1%) | 0.4112 | 2.76 ms |

![Loss Curve](images/loss_curve.png)
![Macro-F1 Curve](images/f1_curve.png)
![Obfuscation Robustness](images/obfuscation_robustness.png)

| Spatial ResNet-18 Confusion Matrix | Markov ResNet-18 Confusion Matrix |
|:----------------------------------:|:---------------------------------:|
| ![Spatial CM](images/cm_spatial_resnet18.png) | ![Markov CM](images/cm_markov_resnet18.png) |
## Presentation
[Presentation Video Link: [link](https://drive.google.com/file/d/11x-Yn5_Suoh47FjzLoIip91Xj82UfPRJ/view?usp=sharing)]
## Demo
![Demo Screenshot](images/csc173_demo_sc.png)
[Demo Video Link: [link](https://drive.google.com/file/d/1o-TEqZY8k6b_IvWx5nNA5-cTrdlgAR4r/view?usp=sharing)]

## Discussion
- **Strengths (The Accuracy–Robustness Crossover):** `spatial_resnet18` excels on clean binaries (**0.9260** Macro-F1, **0.3484** Benign FPR, **1.03 ms** latency) because pretrained ImageNet filters capture macroscopic PE section textures. Under **+50% overlay padding**, however, `spatial_resnet18` drops by 15.3 points (`0.7730`) as the executable is compressed upward and trailing noise floods the bottom third of the canvas. In contrast, `markov_resnet18` retains **98.9%** of its Macro-F1 (**0.8918**) because random overlay bytes smear thinly across all `256 × 256 = 65,536` cells without shifting true instruction-transition coordinates.
- **Architectural Depth Matters for Markov Tensors:** While `markov_cnn` collapses under +50% overlay (`0.5276`, `65.7%` retention), `markov_resnet18` (`0.8918`) demonstrates that deep residual blocks are required to separate invariant transition peaks from low-amplitude background noise.
- **Invariance to `NOP` Masking (`10%`):** Both ResNet-18 models retain **99.7%–100.1%** Macro-F1 under 10% `0x90` masking. In Markov space, `0x90` patches concentrate distortion into a localized crosshair centered at `(144, 144)` (`0x90 -> 0x90`), leaving the remaining 255 byte-transition rows intact.
- **Limitations:** Markov matrix extraction adds ~1.7 ms of CPU preprocessing overhead per sample (`2.76 ms` vs. `1.03 ms`), and heavy commercial packers (e.g., UPX, Themida) that encrypt the entire `.text` section remain challenging for purely static representations.

## Ethical Considerations
- **Dataset & Class Skew:** While the `train` split is balanced (350 samples/class), the `Other` (benign) class exhibits higher intra-class diversity than single malware families, resulting in a non-trivial Benign False Positive Rate (`0.3484`–`0.4112`) that requires human analyst review before automated quarantine.
- **Privacy & Safety:** All training and evaluation samples are static byte-plot visualizations of non-personal software binaries; no personally identifiable information (PII) is present, and no live malware is executed during preprocessing, training, or Streamlit inference.
- **Dual-Use Mitigation:** Adversarial obfuscation simulators (`apply_obfuscation`) operate strictly on image/byte representations for defensive robustness benchmarking rather than generating functional weaponized payloads.

## Conclusion
This project demonstrates that combining **Spatial Byte-Plots** with **Multi-Scale Markov Transition Matrices** resolves a critical blind spot in static visual malware classification: `spatial_resnet18` delivers peak clean accuracy (**0.9260** Macro-F1) and sub-millisecond-scale inference (**1.03 ms**), while `markov_resnet18` provides near-complete immunity (**98.9%** retention) against heavy overlay-padding evasion. Future work includes:
1. **Confidence-Gated Ensemble Fusion:** Routing low-entropy or unpadded binaries to `spatial_resnet18` and high-tail-entropy binaries to `markov_resnet18`.
2. **Entropy-Aware Packer Detection:** Integrating section-level Shannon entropy (`parse_binary_sections`) to flag packed executables prior to classification.
3. **ONNX / TensorRT Edge Export:** Exporting both ResNet-18 branches to ONNX Runtime for sub-millisecond gateway triage.

## Installation
1. Clone repository:
   `git clone https://github.com/Ordinary33/CSC173.git && cd CSC173/final-project`
2. Install dependencies:
   `pip install -r requirements.txt`
3. Prepare dataset & run training / evaluation (optional if using pre-trained weights in `artifacts/`):
   `python src/prepare_data.py --data_dir data/malevis_train_val_300x300 --out_dir artifacts`
   `python src/train.py --branch spatial --arch resnet18 --epochs 12 --batch_size 32 --lr 3e-4`
   `python src/train.py --branch markov --arch resnet18 --epochs 12 --batch_size 32 --lr 3e-4`
   `python src/evaluate.py --metadata_csv artifacts/metadata.csv --artifacts_dir artifacts --images_dir images`
4. Launch the Streamlit Triage & Grad-CAM Dashboard:
   `streamlit run app.py`

**requirements.txt:**
    torch>=2.0.0
    torchvision>=0.15.0
    numpy>=1.24.0
    pandas>=2.0.0
    scikit-learn>=1.3.0
    scipy>=1.10.0
    opencv-python>=4.8.0
    Pillow>=10.0.0
    matplotlib>=3.7.0
    tqdm>=4.65.0
    streamlit>=1.35.0
    pefile>=2023.2.7
    pyelftools>=0.30

## References
[1] Nataraj, L., Karthikeyan, S., Jacob, G., & Manjunath, B. S. "Malware images: visualization and automatic classification," *Proceedings of the 8th International Symposium on Visualization for Cyber Security (VizSec)*, 2011.  
[2] Bozkir, A. S., Cankaya, A. O., & Aydos, M. "Utilization and Comparability of Convolutional Neural Networks on Malware Visualization," *IEEE International Conference on Big Data*, 2019.  
[3] He, K., Zhang, X., Ren, S., & Sun, J. "Deep Residual Learning for Image Recognition," *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.  
[4] Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. "Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization," *IEEE International Conference on Computer Vision (ICCV)*, 2017.

## GitHub Pages
View this project site: [https://Ordinary33.github.io/CSC173/final-project/](https://Ordinary33.github.io/CSC173/final-project/)
