"""End-to-end verification of trained segmentation & classification inference."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
from PIL import Image

from app import load_models, run_inference
from src.config import MANIFEST_PATH


def main() -> None:
    unet, classifier = load_models()
    df = pd.read_csv(MANIFEST_PATH)
    assert len(df) == 458, f"Expected 458 images in manifest, got {len(df)}"

    val_samples = df[df["split"] == "val"].groupby("class_name").first().reset_index()
    assert len(val_samples) == 7, f"Expected 7 classes in validation split, got {len(val_samples)}"

    for _, row in val_samples.iterrows():
        rgb = np.array(Image.open(Path(row["image_path"])).convert("RGB"))
        res = run_inference(rgb, unet, classifier, lesion_threshold=0.38, overlay_alpha=0.48)
        assert res["pred_mask"].shape == rgb.shape[:2]
        assert res["overlay_rgb"].shape == rgb.shape
        assert res["isolated_lesion"].shape == rgb.shape
        assert 0.0 <= res["infected_leaf_pct"] <= 100.0
        print(
            f"{row['class_name']:22s} -> {res['pred_class']:22s} "
            f"({res['confidence']:5.1f}%) | leaf_cov={res['leaf_cov_pct']:5.1f}% | "
            f"infected_leaf={res['infected_leaf_pct']:5.2f}%"
        )
    print("ALL_INFERENCE_CHECKS_PASSED")


if __name__ == "__main__":
    main()
