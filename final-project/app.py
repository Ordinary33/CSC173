import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image

# Ensure src/ modules are importable when launched from project root
ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gradcam import (
    GradCAM,
    compute_section_attribution,
    compute_spatial_zone_energy,
    extract_top_markov_transitions,
    get_target_layer,
    load_checkpoint_model,
    normalize_tensor,
    overlay_heatmap,
)
from preprocessing import (
    apply_obfuscation,
    binary_to_rgb_byteplot,
    compute_shannon_entropy,
    parse_binary_sections,
    to_markov_image,
    to_spatial_image,
)

st.set_page_config(
    page_title="CSC173 | Dual-Branch Malware Triage & Grad-CAM",
    page_icon="🛡️",
    layout="wide",
)

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def get_models():
    loaded = {}
    for tag in ["spatial_resnet18", "markov_resnet18", "spatial_cnn", "markov_cnn"]:
        ckpt_path = ARTIFACTS_DIR / f"{tag}_best.pt"
        if ckpt_path.exists():
            model, ckpt = load_checkpoint_model(ckpt_path, DEVICE)
            loaded[tag] = (model, ckpt)
    return loaded


def predict_with_cam(model, arch: str, feat_rgb: np.ndarray):
    t0 = time.perf_counter()
    inp = normalize_tensor(feat_rgb, DEVICE)
    gcam = GradCAM(model, get_target_layer(model, arch))
    cam, pred_idx, probs = gcam.generate(inp)
    gcam.remove_hooks()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return cam, pred_idx, probs, latency_ms


st.title("🛡️ Dual-Branch Malware Classification & Adversarial Obfuscation Triage")
st.caption(
    "Comparing Spatial Byte-Plots vs. Multi-Scale Markov Transition Matrices "
    "(1-step, 2-step, 4-step) under Simulated Binary Evasion"
)

models_dict = get_models()
if not models_dict:
    st.error("No trained model checkpoints found in `artifacts/*_best.pt`. Run `src/train.py` first.")
    st.stop()

# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Sample Input")
    input_mode = st.radio(
        "Input Source",
        ["Upload File (PNG / EXE / DLL / ELF)", "Pick from Local Test Set"],
    )

    uploaded_file = None
    selected_test_row = None

    if input_mode == "Upload File (PNG / EXE / DLL / ELF)":
        uploaded_file = st.file_uploader(
            "Upload MaleVis PNG or raw binary",
            type=["png", "jpg", "jpeg", "exe", "dll", "elf", "bin"],
        )
    else:
        meta_path = ARTIFACTS_DIR / "metadata.csv"
        if meta_path.exists():
            df_meta = pd.read_csv(meta_path)
            test_df = df_meta[df_meta["split"] == "test"].reset_index(drop=True)
            chosen_class = st.selectbox("Malware Family / Benign", sorted(test_df["class_name"].unique()))
            subset = test_df[test_df["class_name"] == chosen_class].reset_index(drop=True)
            sample_idx = st.slider("Sample Index", 0, max(0, len(subset) - 1), 0)
            selected_test_row = subset.iloc[sample_idx]
        else:
            st.warning("`artifacts/metadata.csv` not found. Use file upload above.")

    st.divider()
    st.header("2. Adversarial Obfuscation")
    pad_pct = st.slider(
        "Appended Overlay Padding (%)",
        min_value=0,
        max_value=50,
        value=0,
        step=5,
        help="Appends high-entropy dead bytes to the end of the binary (+50% triggers Spatial ResNet-18 evasion).",
    )
    nop_mask = st.checkbox(
        "Apply 10% x86 NOP Masking (0x90)",
        value=False,
        help="Replaces ~10% of byte blocks with 0x90 NOP instructions.",
    )
    seed = st.number_input("Obfuscation Random Seed", min_value=0, max_value=99999, value=42)

    st.divider()
    st.header("3. Architecture Family")
    arch_choice = st.selectbox("Backbone", ["resnet18", "cnn"], index=0)

# --- Load & Preprocess Input ---
raw_bytes = None
sections = []
ground_truth = None
sample_label = "Uploaded Sample"

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    sample_label = uploaded_file.name
    if uploaded_file.name.lower().endswith((".png", ".jpg", ".jpeg")):
        import io
        with Image.open(io.BytesIO(file_bytes)) as im:
            base_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    else:
        raw_bytes = file_bytes
        base_rgb, _ = binary_to_rgb_byteplot(raw_bytes)
        sections = parse_binary_sections(raw_bytes)
elif selected_test_row is not None:
    img_path = Path(selected_test_row["image_path"])
    if not img_path.exists():
        st.error(f"Image file not found on disk: `{img_path}`")
        st.stop()
    with Image.open(img_path) as im:
        base_rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
    ground_truth = selected_test_row["class_name"]
    sample_label = f"{ground_truth} ({img_path.name})"
else:
    st.info("Upload a MaleVis PNG / raw binary (`.exe`, `.elf`) or select a test sample from the sidebar.")
    st.stop()

# Apply live evasion stress-test
obf_rgb = apply_obfuscation(base_rgb, pad_pct=pad_pct, nop_mask=nop_mask, seed=int(seed))
spatial_rgb = to_spatial_image(obf_rgb, size=224)
markov_rgb = to_markov_image(obf_rgb)

# Top binary telemetry strip
byte_stream = np.ascontiguousarray(obf_rgb, dtype=np.uint8).ravel()
overall_entropy = compute_shannon_entropy(byte_stream)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Active Sample", sample_label if len(sample_label) < 28 else sample_label[:25] + "...")
m2.metric("Ground Truth", ground_truth if ground_truth else "Unknown (Live Upload)")
m3.metric("Effective Byte Size", f"{byte_stream.size:,} B")
m4.metric("Shannon Entropy", f"{overall_entropy:.3f} / 8.000")

st.divider()

# --- Side-by-Side Branch Inference & Grad-CAM ---
spatial_key = f"spatial_{arch_choice}"
markov_key = f"markov_{arch_choice}"

col_sp, col_mk = st.columns(2)

# Branch A: Spatial Byte-Plot
with col_sp:
    st.subheader(f"Branch A: Spatial Byte-Plot (`{spatial_key}`)")
    if spatial_key in models_dict:
        sp_model, sp_ckpt = models_dict[spatial_key]
        classes = sp_ckpt["classes"]
        sp_cam, sp_idx, sp_probs, sp_ms = predict_with_cam(sp_model, arch_choice, spatial_rgb)
        sp_pred = classes[sp_idx]
        sp_conf = float(sp_probs[sp_idx]) * 100.0

        c1, c2 = st.columns(2)
        c1.metric("Predicted Class", sp_pred)
        c2.metric("Confidence / Latency", f"{sp_conf:.1f}% | {sp_ms:.1f} ms")

        v1, v2 = st.columns(2)
        v1.image(spatial_rgb, caption="Spatial Input (224×224)", use_container_width=True)
        v2.image(overlay_heatmap(spatial_rgb, sp_cam), caption="Spatial Grad-CAM Attribution", use_container_width=True)

        # Dual-Mode Attribution
        if raw_bytes is not None and sections and pad_pct == 0 and not nop_mask:
            st.markdown("**Mode 2: PE/ELF Section Grad-CAM Attribution**")
            sec_df = pd.DataFrame(compute_section_attribution(sp_cam, sections, len(raw_bytes)))
            st.dataframe(sec_df, use_container_width=True, hide_index=True)
        else:
            st.markdown("**Mode 1: Relative Byte-Zone Energy Attribution**")
            zone_energy = compute_spatial_zone_energy(sp_cam)
            st.bar_chart(pd.Series(zone_energy, name="CAM Energy (%)"), height=180)
    else:
        st.warning(f"Checkpoint `{spatial_key}_best.pt` not found.")

# Branch B: Multi-Scale Markov Matrix
with col_mk:
    st.subheader(f"Branch B: Multi-Scale Markov (`{markov_key}`)")
    if markov_key in models_dict:
        mk_model, mk_ckpt = models_dict[markov_key]
        classes = mk_ckpt["classes"]
        mk_cam, mk_idx, mk_probs, mk_ms = predict_with_cam(mk_model, arch_choice, markov_rgb)
        mk_pred = classes[mk_idx]
        mk_conf = float(mk_probs[mk_idx]) * 100.0

        c1, c2 = st.columns(2)
        c1.metric("Predicted Class", mk_pred)
        c2.metric("Confidence / Latency", f"{mk_conf:.1f}% | {mk_ms:.1f} ms")

        v1, v2 = st.columns(2)
        v1.image(markov_rgb, caption="Markov Tensor (R:1, G:2, B:4 lag)", use_container_width=True)
        v2.image(overlay_heatmap(markov_rgb, mk_cam), caption="Markov Grad-CAM Attribution", use_container_width=True)

        st.markdown("**Top Activated Byte-Transition Coordinates (`0x00–0xFF`)**")
        trans_df = pd.DataFrame(extract_top_markov_transitions(mk_cam, markov_rgb, top_k=5))
        st.dataframe(trans_df, use_container_width=True, hide_index=True)
    else:
        st.warning(f"Checkpoint `{markov_key}_best.pt` not found.")