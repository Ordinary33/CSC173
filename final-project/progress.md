# CSC173 Deep Computer Vision Project Progress Report
**Student:** Husnie R. Baddie, 2023-0348  
**Date:** December 7, 2026  
**Repository:** [https://github.com/Ordinary33/CSC173](https://github.com/Ordinary33/CSC173)  

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | MaleVis 300x300 acquired, SHA-256 deduplicated, and stratified into train/val/test splits (`artifacts/metadata.csv`) |
| Feature Engineering Pipeline | ✅ Completed | Implemented dual-branch extraction: Spatial RGB resizing (`224x224`) & Multi-Scale Markov transition matrices (`256x256x3`) |
| Initial Training (Baseline CNN) | ✅ Completed | Trained 4-block Custom CNN baseline on Spatial (`0.8509` Macro-F1) and Markov (`0.8025` Macro-F1) branches |
| Model Fine-tuning (ResNet-18) | ✅ Completed | Fine-tuned ResNet-18 (`layer3`, `layer4`, `fc`) + ran adversarial obfuscation stress-test (`spatial_resnet18`: `0.9260` clean; `markov_resnet18`: `0.9013` clean / `0.8918` under +50% overlay) |
| Streamlit Triage & Grad-CAM App | ⏳ Pending | Dual-mode Grad-CAM byte-offset/PE-ELF attribution interface (`app.py`) queued next |

## 1. Dataset Progress
- **Total images:** 13,746 deduplicated PNGs across MaleVis 300x300 (verified via SHA-256 raw pixel-array hashing)
- **Train/Val/Test split:** Official balanced `train` split retained (`8,814` images; 350 per class) + stratified 50/50 split of `val` into Validation (`2,466`) and held-out Test (`2,466`)
- **Classes implemented:** 26 classes total — 25 malware families (`Adposhel`, `Agent`, `Allaple`, `Amonetize`, `Androm`, `Autorun`, `BrowseFox`, `Dinwod`, `Elex`, `Expiro`, `Fasong`, `HackKMS`, `Hlux`, `Injector`, `InstallCore`, `MultiPlug`, `Neoreklami`, `Neshta`, `Regrun`, `Sality`, `Snarasite`, `Stantinko`, `VBA`, `VBKrypt`, `Vilsel`) plus 1 legitimate/benign class (`Other`)
- **Preprocessing applied:**
  - *Branch A (Spatial Byte-Plot):* Resize(`224x224`), ImageNet channel normalization, domain-valid augmentations (random `NOP`/`0x90` patch masking and simulated trailing overlay padding; no geometric flips/rotations).
  - *Branch B (Multi-Scale Markov Matrix):* C-order RGB stream flattening (`270,000` bytes) -> vectorized `256x256x3` transition probability matrices (`1-step`, `2-step`, and `4-step` byte transitions) with `log1p` scaling.

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training & Evaluation Progress

**Training Curves**
![Loss Curve](images/loss_curve.png)
![Macro-F1 Curve](images/f1_curve.png)

**Held-Out Test Benchmark & Obfuscation Stress-Test (`artifacts/benchmark_results.csv`):**
| Model | Clean Macro-F1 | Overlay +25% (Retention) | Overlay +50% (Retention) | NOP Mask 10% (Retention) | Clean Benign FPR | Inference Latency |
|-------|:--------------:|:------------------------:|:------------------------:|:------------------------:|:----------------:|:-----------------:|
| **`spatial_cnn`** | 0.8509 | 0.8355 (98.2%) | 0.8205 (96.4%) | 0.8475 (99.6%) | 0.4454 | **0.74 ms** |
| **`markov_cnn`** | 0.8025 | 0.7590 (94.6%) | 0.5276 (65.7%) | 0.8027 (100.0%) | 0.4809 | 2.56 ms |
| **`spatial_resnet18`** | **0.9260** | **0.9238 (99.8%)** | 0.7730 (83.5%) | **0.9235 (99.7%)** | **0.3484** | 1.03 ms |
| **`markov_resnet18`** | 0.9013 | 0.8990 (99.7%) | **0.8918 (98.9%)** | 0.9025 (100.1%) | 0.4112 | 2.76 ms |

**Confusion Matrices & Robustness Comparison**
![Obfuscation Robustness](images/obfuscation_robustness.png)
![Spatial ResNet-18 Confusion Matrix](images/cm_spatial_resnet18.png)
![Markov ResNet-18 Confusion Matrix](images/cm_markov_resnet18.png)

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Cross-split duplicate image variants in raw dataset | ✅ Resolved | Added SHA-256 raw pixel-array hashing in `src/prepare_data.py` before stratified `val`/`test` splitting (`13,746` unique images verified) |
| Standard CV augmentations (flips/rotations) corrupt binary byte semantics | ✅ Resolved | Replaced geometric transforms with binary-valid `NOP` (`0x90`) block masking and simulated trailing overlay padding in `src/train.py` |
| Cloud GPU quota limits & CPU I/O bottleneck during Markov caching | ✅ Resolved | Trained Custom CNN baselines on Colab T4, synced checkpoints via Drive, and completed ResNet-18 fine-tuning and evaluation locally on RTX 3050 CUDA |
| Imbalanced validation support across `Other` (benign) vs. malware classes | ✅ Resolved | Evaluated all four models using **Macro-F1**, retention under obfuscation, and **Benign False Positive Rate (FPR)** |
| Loss of exact PE/ELF section headers in pre-rendered MaleVis PNGs | 🔄 In Progress | Implementing dual-mode Grad-CAM attribution (`src/gradcam.py` & `app.py`): relative byte-zone energy (`Header`/`Body`/`Tail`) on PNGs + `pefile`/`pyelftools` section mapping on live `.exe`/`.elf` uploads |

## 4. Next Steps (Before Final Submission)
- [x] Complete training of all 4 model variants (`spatial_cnn`, `markov_cnn`, `spatial_resnet18`, `markov_resnet18`) and export final training curves
- [x] Run adversarial obfuscation stress-test (25% & 50% appended overlay padding + 10% `NOP` masking) across all 4 models
- [ ] Implement Dual-Mode Grad-CAM attribution (`src/gradcam.py`) and build `app.py` Streamlit dashboard with real-time obfuscation sliders
- [ ] Record 5-minute live demo video showcasing clean vs. padded evasion robustness
- [ ] Finalize `README.md` with complete benchmark tables, confusion matrices, and setup instructions
