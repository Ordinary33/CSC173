# CSC173 Deep Computer Vision Project Proposal
**Student:** Husnie R. Baddie, 2023-0348  
**Date:** December 4, 2026

## 1. Project Title 
Adversarially Robust Binary Visualization: Comparing Spatial Byte-Plots and Multi-Scale Markov Transition Matrices with Offset-Mapped Grad-CAM for Static Malware Attribution

## 2. Problem Statement
Vision-based static malware analysis converts un-executed binary executables into 2D images so deep convolutional neural networks can classify malware families without risking sandbox execution. However, standard pipelines rely on naive whole-image resizing that distorts spatial layouts whenever malware authors append trailing overlay bytes or dead-code padding, while also applying invalid geometric augmentations (such as horizontal flips) that destroy sequential instruction semantics. Furthermore, existing student implementations act as black-box classifiers without explaining which byte offsets or executable sections drive predictions. This project addresses these gaps by comparing spatial byte-plots against size-invariant Markov byte-transition matrices under simulated obfuscation attacks, paired with an interactive Streamlit triage dashboard that maps Grad-CAM activations back to binary regions and executable headers—providing a fast, zero-execution malware screening tool suitable for resource-constrained local institutions and campus networks.

## 3. Objectives
- Develop and train dual-representation deep computer vision models (a baseline 4-block custom CNN and fine-tuned ResNet-18) comparing Spatial RGB Byte-Plots against Multi-Scale Markov Byte-Transition Matrices ($256 \times 256 \times 3$), targeting a clean Macro-F1 score above 0.94 across all 26 classes.
- Implement a complete, reproducible training and evaluation pipeline in PyTorch incorporating SHA-256 deduplication, domain-valid binary augmentations (random `NOP`/`0x90` byte-block masking and simulated overlay padding), and adversarial obfuscation stress-testing (25% and 50% appended overlay attacks).
- Deploy an interactive Streamlit live triage application featuring real-time obfuscation sliders and dual-mode Grad-CAM attribution that maps visual model attention back to relative byte regions and PE/ELF section headers (`.text`, `.rdata`, `.rsrc`).

## 4. Dataset Plan
- **Source:** MaleVis (Malware Evaluation with Vision) $300 \times 300$ RGB dataset via Kaggle (`malevis-dataset`), containing 14,226 pre-rendered RGB byte-plot PNG images (~1.6 GB total).
- **Classes:** 26 classes total — 25 distinct malware families (`Adposhel`, `Agent`, `Allaple`, `Amonetize`, `Androm`, `Autorun`, `BrowseFox`, `Dinwod`, `Elex`, `Expiro`, `Fasong`, `HackKMS`, `Hlux`, `Injector`, `InstallCore`, `MultiPlug`, `Neoreklami`, `Neshta`, `Regrun`, `Sality`, `Snarasite`, `Stantinko`, `VBA`, `VBKrypt`, `Vilsel`) plus 1 legitimate/benign cleanware class (`Other`).
- **Acquisition & Splitting Plan:** Acquired via public Kaggle archive. After SHA-256 pixel-array deduplication, the balanced official training partition (9,100 images; 350 per class) is retained for training, while the remaining 5,126 validation images undergo a stratified 50/50 split into dedicated Validation (2,563) and held-out Test (2,563) sets. Harmless local `.exe`/`.elf` system binaries will also be used to verify live binary-to-image conversion and PE/ELF section mapping in the demo.

## 5. Technical Approach
- **Architecture Sketch:**

      MaleVis 300x300 RGB Dataset / Live (.exe, .elf)
        ├──► Branch A (Spatial Plot): Resize to 224x224x3 RGB Byte-Plot
        └──► Branch B (Markov Matrix): Flatten RGB Stream -> 256x256x3 Transition Tensor (1, 2, 4-step)
                       │
                       ▼
             [Baseline Custom CNN]  vs.  [Fine-Tuned ResNet-18]
                       │
                       ▼
        [Clean Macro-F1 + Obfuscation Stress-Test (25%/50% Overlay Padding & 10% NOP Masking)]
                       │
                       ▼
        [Streamlit Triage App: Dual-Mode Grad-CAM -> Byte Offsets & PE/ELF Section Attribution]

- **Model:** 4-block Custom CNN (`Conv2d -> BatchNorm -> ReLU -> MaxPool` with Global Average Pooling) as baseline; Pre-trained `ResNet-18` (fine-tuning `layer3`, `layer4`, and a 26-class linear head) for transfer learning across both input representations.
- **Framework & Tooling:** Python, PyTorch, Torchvision, OpenCV, NumPy, Scikit-Learn, `pefile` / `pyelftools` (binary header parsing), and Streamlit (interactive demo interface).
- **Hardware:** Google Colab (NVIDIA T4 GPU) for model training and obfuscation stress-test evaluation; local laptop CPU/GPU for Streamlit application development and live defense presentation.

## 6. Expected Challenges & Mitigations
- **Challenge 1 — Spatial Layout Distortion from Overlay Padding:** Appending trailing bytes compresses spatial byte-plots vertically during resizing, degrading standard CNN accuracy.  
  **Mitigation:** Introduce Branch B (Multi-Scale Markov Byte-Transition Matrices), which projects adjacent and skip-bigram byte transitions onto a fixed $256 \times 256$ probability grid invariant to file length and appended padding.
- **Challenge 2 — Invalid Standard Vision Augmentations & Data Leakage:** Geometric flips/rotations corrupt executable byte ordering, and duplicate binary variants across splits inflate accuracy.  
  **Mitigation:** Deduplicate all samples via SHA-256 hashing prior to splitting and replace geometric transforms with binary-valid augmentations (`NOP`/`0x90` patch cutout and simulated trailing overlay padding).
- **Challenge 3 — Loss of Exact PE/ELF Headers in Pre-Rendered MaleVis PNGs:** Because MaleVis distributes pre-rendered images rather than raw executables, exact PE/ELF section boundaries are not directly parsable on dataset images.  
  **Mitigation:** Implement dual-mode Grad-CAM attribution—reporting relative byte-zone energy (`Header 0–15%`, `Body 15–75%`, `Tail 75–100%`) on MaleVis test PNGs while executing full `pefile`/`pyelftools` section header mapping (`.text`, `.rdata`, `.rsrc`) when raw `.exe`/`.elf` binaries are uploaded in Streamlit.