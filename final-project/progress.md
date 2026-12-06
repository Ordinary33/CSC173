# CSC173 Deep Computer Vision Project Progress Report
**Student:** [Your Name], [ID]  
**Date:** December 6, 2026  
**Repository:** [https://github.com/yourusername/CSC173-DeepCV-YourLastName](https://github.com/yourusername/CSC173-DeepCV-YourLastName)  

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation | ✅ Completed | MaleVis 300x300 acquired, SHA-256 deduplicated, and stratified into train/val/test splits (`artifacts/metadata.csv`) |
| Feature Engineering Pipeline | ✅ Completed | Implemented dual-branch extraction: Spatial RGB resizing (`224x224`) & Multi-Scale Markov transition matrices (`256x256x3`) |
| Initial Training (Baseline CNN) | 🔄 In Progress | Training 4-block Custom CNN baseline on Spatial and Markov branches |
| Model Fine-tuning (ResNet-18) | ⏳ Pending | Transfer learning (`layer3`, `layer4`, `fc`) + obfuscation stress-test scheduled next |
| Streamlit Triage & Grad-CAM App | ⏳ Not Started | Dual-mode Grad-CAM byte-offset/PE-ELF attribution interface queued after evaluation |

## 1. Dataset Progress
- **Total images:** 14,226 raw PNGs across MaleVis 300x300 (`[X]` unique images retained after SHA-256 pixel deduplication)
- **Train/Val/Test split:** Official balanced `train` split retained (`~9,100` images; 350 per class) + stratified 50/50 split of `val` into Validation (`~2,563`) and held-out Test (`~2,563`)
- **Classes implemented:** 26 classes total — 25 malware families (`Adposhel`, `Agent`, `Allaple`, `Amonetize`, `Androm`, `Autorun`, `BrowseFox`, `Dinwod`, `Elex`, `Expiro`, `Fasong`, `HackKMS`, `Hlux`, `Injector`, `InstallCore`, `MultiPlug`, `Neoreklami`, `Neshta`, `Regrun`, `Sality`, `Snarasite`, `Stantinko`, `VBA`, `VBKrypt`, `Vilsel`) plus 1 legitimate/benign class (`Other`)
- **Preprocessing applied:**
  - *Branch A (Spatial Byte-Plot):* Resize(`224x224`), ImageNet channel normalization, domain-valid augmentations (random `NOP`/`0x90` patch masking and simulated trailing overlay padding; no geometric flips/rotations).
  - *Branch B (Multi-Scale Markov Matrix):* C-order RGB stream flattening (`270,000` bytes) -> vectorized `256x256x3` transition probability matrices (`1-step`, `2-step`, and `4-step` byte transitions) with `log1p` scaling.

**Sample data preview:**
![Dataset Sample](images/dataset_sample.png)

## 2. Training Progress

**Training Curves (so far)**
![Loss Curve](images/loss_curve.png)
![Macro-F1 Curve](images/f1_curve.png)

**Current Metrics (Baseline Custom CNN — Initial Run):**
| Metric | Spatial CNN (Train / Val) | Markov CNN (Train / Val) |
|--------|---------------------------|--------------------------|
| Cross-Entropy Loss | `[0.XX]` / `[0.XX]` | `[0.XX]` / `[0.XX]` |
| Macro-F1 Score | `[XX.X%]` / `[XX.X%]` | `[XX.X%]` / `[XX.X%]` |
| Weighted-F1 Score | `[XX.X%]` / `[XX.X%]` | `[XX.X%]` / `[XX.X%]` |
| Benign False Positive Rate | `[X.X%]` / `[X.X%]` | `[X.X%]` / `[X.X%]` |

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| Cross-split duplicate image variants in raw dataset | 🔄 Ongoing | Added SHA-256 raw pixel-array hashing in `src/prepare_data.py` before splitting `val` and `test` |
| Standard CV augmentations (flips/rotations) corrupt binary byte semantics | ⏳ Planned | Replaced geometric transforms with binary-valid `NOP` (`0x90`) block masking and simulated overlay padding |
| Loss of exact PE/ELF section headers in pre-rendered MaleVis PNGs | ⏳ Planned | Designed dual-mode Grad-CAM attribution: relative byte-zone energy (`Header`/`Body`/`Tail`) on PNGs + full `pefile`/`pyelftools` section mapping on live `.exe`/`.elf` uploads |
| Imbalanced validation support across `Other` (benign) vs. malware classes | ⏳ Planned | Evaluating models primarily via **Macro-F1** and per-class recall rather than raw accuracy |

## 4. Next Steps (Before Final Submission)
- [ ] Complete training of all 4 model variants (`spatial_cnn`, `markov_cnn`, `spatial_resnet18`, `markov_resnet18`) and export final training curves
- [ ] Run adversarial obfuscation stress-test (25% & 50% appended overlay padding + 10% `NOP` masking) across all 4 models
- [ ] Build and verify `app.py` Streamlit dashboard with real-time obfuscation sliders and Dual-Mode Grad-CAM attribution
- [ ] Record 5-minute live demo video showcasing clean vs. padded evasion robustness
- [ ] Finalize `README.md` with complete benchmark tables, confusion matrices, and setup instructions