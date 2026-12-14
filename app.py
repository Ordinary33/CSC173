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
    page_title="CSC173 | Malware Triage",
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
    try:
        cam, pred_idx, probs = gcam.generate(inp)
    finally:
        gcam.remove_hooks()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return cam, pred_idx, probs, latency_ms


def prediction_status(prediction: str, ground_truth: str | None) -> str:
    if ground_truth is not None:
        return "✅ Match" if prediction == ground_truth else "⚠️ Evaded"
    return "Benign (Other)" if prediction.lower() == "other" else "Malware"


def render_images(input_rgb: np.ndarray, cam: np.ndarray, image_mode: str):
    if image_mode == "Side-by-Side":
        input_col, cam_col = st.columns(2)
        input_col.image(input_rgb, caption="Input", use_container_width=True)
        cam_col.image(overlay_heatmap(input_rgb, cam), caption="Grad-CAM", use_container_width=True)
    else:
        st.image(overlay_heatmap(input_rgb, cam), caption="Grad-CAM", use_container_width=True)


def render_prediction(model_data, model_key: str, arch: str, input_rgb: np.ndarray,
                      branch_name: str, ground_truth: str | None, image_mode: str,
                      attribution, raw_bytes=None, sections=None):
    with st.container(border=True):
        st.markdown(f"**{branch_name}** · `{model_key}`")
        if model_data is None:
            st.warning(f"Checkpoint `{model_key}_best.pt` not found.")
            return

        model, checkpoint = model_data
        cam, pred_idx, probs, latency_ms = predict_with_cam(model, arch, input_rgb)
        prediction = checkpoint["classes"][pred_idx]
        confidence = float(probs[pred_idx])

        result_cols = st.columns([2, 1, 1.5])
        result_cols[0].markdown(f"**{prediction}** · {prediction_status(prediction, ground_truth)}")
        result_cols[1].metric("Confidence", f"{confidence * 100:.1f}%")
        result_cols[2].metric("Latency", f"{latency_ms:.1f} ms")

        render_images(input_rgb, cam, image_mode)
        if attribution == "sections":
            section_df = pd.DataFrame(compute_section_attribution(cam, sections or [], len(raw_bytes)))
            st.dataframe(section_df, use_container_width=True, hide_index=True)
        elif attribution == "zones":
            zone_energy = compute_spatial_zone_energy(cam)
            st.bar_chart(pd.Series(zone_energy, name="Energy (%)"), height=160, use_container_width=True)
        else:
            transitions = pd.DataFrame(extract_top_markov_transitions(cam, input_rgb, top_k=5))
            st.dataframe(transitions, use_container_width=True, hide_index=True)


st.title("Malware Triage")
models_dict = get_models()
if not models_dict:
    st.error("No trained model checkpoints found. Run `src/train.py` first.")
    st.stop()

# --- Sidebar ---
meta_path = ARTIFACTS_DIR / "metadata.csv"
test_df = pd.DataFrame()
if meta_path.exists():
    meta_df = pd.read_csv(meta_path)
    test_df = meta_df[meta_df["split"] == "test"].reset_index(drop=True)

with st.sidebar:
    st.subheader("Sample")
    input_mode = st.radio("Input Source", ["Test Set", "Upload File"], horizontal=True)
    uploaded_file = None
    selected_test_row = None

    if input_mode == "Upload File":
        uploaded_file = st.file_uploader("Sample file", type=["png", "jpg", "jpeg", "exe", "dll", "elf", "bin"])
    elif not test_df.empty:
        classes_in_test = sorted(test_df["class_name"].unique())
        chosen_class = st.selectbox("Class", classes_in_test)
        subset = test_df[test_df["class_name"] == chosen_class].reset_index(drop=True)
        sample_idx = st.slider("Sample", 0, max(0, len(subset) - 1), 0)
        selected_test_row = subset.iloc[sample_idx]
    else:
        st.caption("Test set unavailable")

    st.subheader("Obfuscation")
    pad_pct = st.slider("Overlay Padding (%)", 0, 50, 0, 5)
    nop_mask = st.toggle("10% NOP Masking", value=False)
    with st.expander("Advanced"):
        seed = st.number_input("Random Seed", min_value=0, max_value=99999, value=42)

    st.subheader("Backbone")
    arch_choice = st.selectbox("Architecture", ["resnet18", "cnn"], index=0, label_visibility="collapsed")

# --- Input preparation ---
raw_bytes = None
sections = []
ground_truth = None
sample_label = "Uploaded Sample"
base_rgb = None

if uploaded_file is not None:
    file_bytes = uploaded_file.read()
    sample_label = uploaded_file.name
    if uploaded_file.name.lower().endswith((".png", ".jpg", ".jpeg")):
        import io
        with Image.open(io.BytesIO(file_bytes)) as image:
            base_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        raw_bytes = file_bytes
        base_rgb, _ = binary_to_rgb_byteplot(raw_bytes)
        sections = parse_binary_sections(raw_bytes)
elif selected_test_row is not None:
    img_path = Path(selected_test_row["image_path"])
    if not img_path.is_absolute():
        img_path = ROOT_DIR / img_path
    if not img_path.exists():
        st.error(f"Sample file not found: `{img_path.name}`")
        st.stop()
    with Image.open(img_path) as image:
        base_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    ground_truth = selected_test_row["class_name"]
    sample_label = img_path.name
else:
    st.info("Choose a test sample or upload a file.")
    st.stop()

obf_rgb = apply_obfuscation(base_rgb, pad_pct=pad_pct, nop_mask=nop_mask, seed=int(seed))
spatial_rgb = to_spatial_image(obf_rgb, size=224)
markov_rgb = to_markov_image(obf_rgb)
byte_stream = np.ascontiguousarray(obf_rgb, dtype=np.uint8).ravel()
overall_entropy = compute_shannon_entropy(byte_stream)

image_mode = st.radio("View", ["Side-by-Side", "Grad-CAM Only"], horizontal=True, label_visibility="collapsed")
with st.container(border=True):
    summary = st.columns([2.6, 1, 1, 1.5])
    summary[0].markdown(f"**Target / Truth**  \n{sample_label} · {ground_truth or 'Unknown'}")
    summary[1].markdown(f"**File Size**  \n{byte_stream.size:,} B")
    summary[2].markdown(f"**Entropy**  \n{overall_entropy:.3f} / 8")
    obfuscation = " + ".join(part for part in ([f"+{pad_pct}% Overlay"] if pad_pct else []) + (["NOP"] if nop_mask else [])) or "Clean"
    summary[3].markdown(f"**Obfuscation**  \n{obfuscation}")

spatial_key = f"spatial_{arch_choice}"
markov_key = f"markov_{arch_choice}"
branch_a, branch_b = st.columns(2)

with branch_a:
    render_prediction(
        models_dict.get(spatial_key), spatial_key, arch_choice, spatial_rgb,
        "Branch A · Spatial Byte-Plot", ground_truth, image_mode,
        "sections" if raw_bytes is not None and sections and pad_pct == 0 and not nop_mask else "zones",
        raw_bytes, sections,
    )

with branch_b:
    render_prediction(
        models_dict.get(markov_key), markov_key, arch_choice, markov_rgb,
        "Branch B · Multi-Scale Markov", ground_truth, image_mode, "transitions",
    )

with st.expander("📊 Model Benchmark Reference"):
    benchmark_path = ARTIFACTS_DIR / "benchmark_results.csv"
    if benchmark_path.exists():
        st.dataframe(pd.read_csv(benchmark_path), use_container_width=True, hide_index=True)
    else:
        st.caption("No benchmark reference available.")
