"""Streamlit web application for Paddy Plant Disease Segmentation & Classification."""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

from src.config import (
    CLS_METRICS_PATH,
    CLS_MODEL_PATH,
    DISEASE_CLASSES,
    DISEASE_DISPLAY_NAMES,
    DISEASE_INFO,
    IMG_SIZE,
    MANIFEST_PATH,
    MODELS_DIR,
    PREVIEWS_DIR,
    RAW_DATA_DIR,
    SEG_CLASS_NAMES,
    SEG_METRICS_PATH,
    SEG_PALETTE_RGB,
    UNET_MODEL_PATH,
)
from src.pseudo_masks import colorize_mask, overlay_mask_on_image


st.set_page_config(
    page_title="Paddy Plant Disease Segmentation",
    page_icon="🌾",
    layout="wide",
)


@st.cache_resource
def load_models() -> tuple[tf.keras.Model, tf.keras.Model]:
    if not UNET_MODEL_PATH.exists() or not CLS_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained models not found. Run `python -m src.train` first."
        )
    unet = tf.keras.models.load_model(str(UNET_MODEL_PATH), compile=False)
    classifier = tf.keras.models.load_model(str(CLS_MODEL_PATH), compile=False)
    return unet, classifier


@st.cache_data
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_manifest() -> pd.DataFrame | None:
    if not MANIFEST_PATH.exists():
        return None
    return pd.read_csv(MANIFEST_PATH)


def severity_badge(lesion_over_leaf_pct: float, predicted_class: str) -> tuple[str, str]:
    if predicted_class == "Healthy Rice Leaf" and lesion_over_leaf_pct < 2.0:
        return "Healthy", "normal"
    if lesion_over_leaf_pct < 1.0:
        return "Healthy / Trace", "normal"
    if lesion_over_leaf_pct < 10.0:
        return "Mild", "normal"
    if lesion_over_leaf_pct < 25.0:
        return "Moderate", "off"
    return "Severe", "inverse"


def run_inference(
    rgb_image: np.ndarray,
    unet: tf.keras.Model,
    classifier: tf.keras.Model,
    lesion_threshold: float,
    overlay_alpha: float,
) -> dict:
    orig_h, orig_w = rgb_image.shape[:2]
    resized = cv2.resize(rgb_image, IMG_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32) / 255.0, axis=0)

    seg_probs = unet.predict(batch, verbose=0)[0]  # (H, W, 3)
    cls_probs = classifier.predict(batch, verbose=0)[0]  # (7,)

    # Apply adjustable sensitivity on lesion probability channel
    pred_mask_small = np.argmax(seg_probs, axis=-1).astype(np.uint8)
    lesion_prob_small = seg_probs[:, :, 2]
    pred_mask_small[lesion_prob_small >= lesion_threshold] = 2

    # Resize outputs back to original image dimensions for crisp display
    pred_mask = cv2.resize(pred_mask_small, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
    lesion_prob = cv2.resize(lesion_prob_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    mask_rgb = colorize_mask(pred_mask, SEG_PALETTE_RGB)
    overlay_rgb = overlay_mask_on_image(rgb_image, pred_mask, alpha=overlay_alpha)

    # Heatmap of lesion probability
    heatmap_bgr = cv2.applyColorMap((np.clip(lesion_prob, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    heatmap_blend = cv2.addWeighted(rgb_image, 0.45, heatmap_rgb, 0.55, 0)

    # Isolated diseased regions
    isolated_lesion = np.zeros_like(rgb_image)
    isolated_lesion[pred_mask == 2] = rgb_image[pred_mask == 2]

    total_px = float(pred_mask.size)
    bg_px = float(np.sum(pred_mask == 0))
    healthy_px = float(np.sum(pred_mask == 1))
    lesion_px = float(np.sum(pred_mask == 2))
    leaf_px = healthy_px + lesion_px

    leaf_cov_pct = (leaf_px / total_px) * 100.0
    infected_leaf_pct = (lesion_px / leaf_px * 100.0) if leaf_px > 0 else 0.0

    pred_idx = int(np.argmax(cls_probs))
    pred_class = DISEASE_CLASSES[pred_idx]
    confidence = float(cls_probs[pred_idx]) * 100.0

    return {
        "pred_mask": pred_mask,
        "mask_rgb": mask_rgb,
        "overlay_rgb": overlay_rgb,
        "heatmap_blend": heatmap_blend,
        "isolated_lesion": isolated_lesion,
        "leaf_cov_pct": leaf_cov_pct,
        "infected_leaf_pct": infected_leaf_pct,
        "bg_pct": bg_px / total_px * 100.0,
        "healthy_pct": healthy_px / total_px * 100.0,
        "lesion_pct": lesion_px / total_px * 100.0,
        "pred_class": pred_class,
        "confidence": confidence,
        "cls_probs": cls_probs,
    }


def main() -> None:
    st.title("🌾 Paddy Plant Disease Segmentation & Diagnosis")
    st.caption(
        "TensorFlow U-Net Semantic Segmentation CNN + MobileNetV2 Disease Classifier trained on all 458 dataset images."
    )

    try:
        unet, classifier = load_models()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    manifest = load_manifest()
    seg_metrics = load_json(SEG_METRICS_PATH)
    cls_metrics = load_json(CLS_METRICS_PATH)

    with st.sidebar:
        st.header("Input & Controls")
        input_mode = st.radio(
            "Image Source",
            ["Upload Paddy Leaf Image", "Pick from Dataset"],
            index=0,
        )

        selected_rgb: np.ndarray | None = None
        sample_truth: str | None = None
        sample_split: str | None = None

        if input_mode == "Upload Paddy Leaf Image":
            uploaded = st.file_uploader(
                "Upload a rice/paddy leaf image",
                type=["jpg", "jpeg", "png", "bmp"],
            )
            if uploaded is not None:
                pil_img = Image.open(uploaded).convert("RGB")
                selected_rgb = np.array(pil_img)
        else:
            if manifest is not None and len(manifest) > 0:
                chosen_class = st.selectbox("Filter by Disease Folder", DISEASE_CLASSES)
                subset = manifest[manifest["class_name"] == chosen_class]
                split_filter = st.radio("Dataset Split", ["val", "train", "all"], horizontal=True)
                if split_filter != "all":
                    filtered = subset[subset["split"] == split_filter]
                    if len(filtered) > 0:
                        subset = filtered

                filenames = [Path(p).name for p in subset["image_path"]]
                chosen_file = st.selectbox("Select Image", filenames)
                row = subset.iloc[filenames.index(chosen_file)]
                img_path = Path(row["image_path"])
                if not img_path.exists():
                    # Fallback for when project is moved to another laptop or directory
                    img_path = RAW_DATA_DIR / row["class_name"] / img_path.name
                if img_path.exists():
                    selected_rgb = np.array(Image.open(img_path).convert("RGB"))
                    sample_truth = row["class_name"]
                    sample_split = row["split"]
            else:
                st.warning("Dataset manifest not found. Please upload an image.")

        st.divider()
        st.subheader("Segmentation Settings")
        lesion_threshold = st.slider(
            "Lesion Sensitivity Threshold",
            min_value=0.15,
            max_value=0.80,
            value=0.38,
            step=0.01,
            help="Lower values highlight subtler diseased tissue; higher values keep only high-confidence lesions.",
        )
        overlay_alpha = st.slider(
            "Overlay Opacity",
            min_value=0.15,
            max_value=0.85,
            value=0.48,
            step=0.02,
        )

        st.divider()
        st.markdown("**Mask Legend**")
        st.markdown(
            "🟩 **Healthy Leaf** &nbsp;|&nbsp; 🟥 **Diseased Lesion** &nbsp;|&nbsp; ⬛ **Background**"
        )

    tab_predict, tab_analytics = st.tabs(["🔬 Segment & Diagnose", "📊 Training & Dataset Analytics"])

    with tab_predict:
        if selected_rgb is None:
            st.info(
                "Upload a paddy leaf image from the sidebar, or switch to **Pick from Dataset** to test on validation images."
            )
        else:
            with st.spinner("Running U-Net segmentation & CNN disease classification..."):
                res = run_inference(
                    selected_rgb, unet, classifier, lesion_threshold, overlay_alpha
                )

            pred_display = DISEASE_DISPLAY_NAMES.get(res["pred_class"], res["pred_class"])
            sev_label, sev_delta_color = severity_badge(
                res["infected_leaf_pct"], res["pred_class"]
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted Disease", pred_display, f"{res['confidence']:.1f}% confidence")
            m2.metric("Infected Leaf Area", f"{res['infected_leaf_pct']:.2f}%", f"Severity: {sev_label}", delta_color=sev_delta_color)
            m3.metric("Leaf Coverage", f"{res['leaf_cov_pct']:.1f}%", f"Healthy px: {res['healthy_pct']:.1f}%")
            if sample_truth is not None:
                truth_display = DISEASE_DISPLAY_NAMES.get(sample_truth, sample_truth)
                match_txt = "Correct match" if sample_truth == res["pred_class"] else "Mismatch"
                m4.metric("Ground Truth Label", truth_display, f"{sample_split} | {match_txt}")
            else:
                m4.metric("Lesion Pixels (% Frame)", f"{res['lesion_pct']:.2f}%")

            st.subheader("Segmentation Views")
            c1, c2, c3, c4 = st.columns(4)
            c1.image(selected_rgb, caption="1. Original Image", width="stretch")
            c2.image(res["mask_rgb"], caption="2. U-Net 3-Class Mask", width="stretch")
            c3.image(res["overlay_rgb"], caption="3. Leaf & Lesion Overlay", width="stretch")
            c4.image(res["heatmap_blend"], caption="4. Lesion Probability Heatmap", width="stretch")

            col_left, col_right = st.columns([1, 1.2])
            with col_left:
                st.subheader("Isolated Diseased Region")
                st.image(
                    res["isolated_lesion"],
                    caption="Extracted Lesion Tissue Only",
                    width="stretch",
                )

                # Download segmented overlay
                out_pil = Image.fromarray(res["overlay_rgb"])
                buf = io.BytesIO()
                out_pil.save(buf, format="PNG")
                st.download_button(
                    "⬇️ Download Segmented Overlay (PNG)",
                    data=buf.getvalue(),
                    file_name="paddy_segmented_overlay.png",
                    mime="image/png",
                )

            with col_right:
                st.subheader("Disease Class Probabilities")
                prob_df = pd.DataFrame(
                    {
                        "Disease": [DISEASE_DISPLAY_NAMES.get(c, c) for c in DISEASE_CLASSES],
                        "Probability (%)": np.round(res["cls_probs"] * 100.0, 2),
                    }
                ).sort_values("Probability (%)", ascending=False)
                st.bar_chart(prob_df.set_index("Disease"), height=260)

                info = DISEASE_INFO.get(res["pred_class"], {})
                if info:
                    st.subheader(f"Agronomic Summary: {pred_display}")
                    st.markdown(f"- **Pathogen / Cause:** {info['cause']}")
                    st.markdown(f"- **Visual Symptoms:** {info['symptoms']}")
                    st.markdown(f"- **Recommended Management:** {info['management']}")

    with tab_analytics:
        st.subheader("Model Evaluation Summary")
        k1, k2, k3, k4 = st.columns(4)
        if seg_metrics:
            k1.metric("U-Net Mean IoU (Val)", f"{seg_metrics['mean_iou']:.3f}")
            k2.metric("U-Net Mean Dice (Val)", f"{seg_metrics['mean_dice']:.3f}")
            k3.metric("U-Net Pixel Accuracy", f"{seg_metrics['pixel_accuracy'] * 100:.1f}%")
        if cls_metrics:
            k4.metric("Classifier Val Accuracy", f"{cls_metrics['val_accuracy'] * 100:.1f}%", f"Macro F1: {cls_metrics['macro_f1']:.3f}")

        if seg_metrics:
            st.markdown("#### U-Net Per-Class Segmentation Metrics")
            seg_df = pd.DataFrame(seg_metrics["per_class"]).T
            seg_df.index.name = "Segment Class"
            st.dataframe(seg_df, width="stretch")

        if cls_metrics:
            st.markdown("#### 7-Class Disease Classifier Validation Report")
            cls_df = pd.DataFrame(cls_metrics["per_class"]).T
            cls_df.index.name = "Disease Class"
            st.dataframe(cls_df, width="stretch")

        p1, p2 = st.columns(2)
        seg_hist_img = MODELS_DIR / "seg_history.png"
        cls_hist_img = MODELS_DIR / "cls_history.png"
        cm_img = MODELS_DIR / "confusion_matrix.png"
        if seg_hist_img.exists():
            p1.image(str(seg_hist_img), caption="U-Net Segmentation Training Curves", width="stretch")
        if cls_hist_img.exists():
            p2.image(str(cls_hist_img), caption="Disease Classifier Training Curves", width="stretch")
        if cm_img.exists():
            st.image(str(cm_img), caption="Validation Confusion Matrix (7 Classes)", width=620)

        if manifest is not None:
            st.markdown("#### Dataset Distribution (All 458 Images)")
            dist = (
                manifest.groupby("class_name")
                .agg(
                    Images=("image_path", "count"),
                    Avg_Healthy_Pct=("healthy_pct", "mean"),
                    Avg_Lesion_Pct=("lesion_pct", "mean"),
                )
                .round(2)
            )
            st.dataframe(dist, width="stretch")

        if PREVIEWS_DIR.exists():
            preview_files = sorted(PREVIEWS_DIR.glob("*.png"))
            if preview_files:
                st.markdown("#### Sample Pseudo-Masks Used for U-Net Training (Original | Mask | Overlay)")
                cols = st.columns(2)
                for idx, pf in enumerate(preview_files[:6]):
                    cols[idx % 2].image(str(pf), caption=pf.stem, width="stretch")


if __name__ == "__main__":
    main()
