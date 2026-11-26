"""Generate 3-class leaf & lesion pseudo-masks from raw paddy disease images.

Classes:
    0 -> Background (soil, mud, water, shadows, studio paper)
    1 -> Healthy Leaf Tissue (green paddy foliage)
    2 -> Diseased / Lesion Tissue (brown spots, blast lesions, yellowing, white streaks)
"""

from __future__ import annotations

import cv2
import numpy as np


def _keep_main_components(binary_mask: np.ndarray, min_area_ratio: float = 0.005) -> np.ndarray:
    """Remove tiny noisy speckles while keeping meaningful leaf/lesion components."""
    h, w = binary_mask.shape
    min_area = max(16, int(h * w * min_area_ratio))
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    cleaned = np.zeros_like(binary_mask, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label_id] = 1
    return cleaned


def _detect_white_studio_background(bgr: np.ndarray) -> bool:
    """Detect whether the image has a bright uniform background (e.g., Leaf smut scans)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    border = np.concatenate([
        hsv[0, :, :],
        hsv[-1, :, :],
        hsv[:, 0, :],
        hsv[:, -1, :],
    ], axis=0)
    bright_low_sat = np.mean((border[:, 1] < 45) & (border[:, 2] > 180))
    return float(bright_low_sat) > 0.55


def generate_pseudo_mask(bgr: np.ndarray, class_name: str | None = None) -> np.ndarray:
    """Create a 3-class uint8 mask (0=bg, 1=healthy leaf, 2=lesion) for a BGR image."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    l_ch = lab[:, :, 0].astype(np.int16)
    a_ch = lab[:, :, 1].astype(np.int16)
    b_ch = lab[:, :, 2].astype(np.int16)

    # Excess Green Index separates green paddy foliage from soil/water/paper
    exg = 2.0 * g - r - b

    is_studio = _detect_white_studio_background(bgr)

    if is_studio:
        # Studio background: exclude bright paper and neutral gray drop-shadows around leaf edge
        neutral_gray_shadow = (
            (sat < 48) & (np.abs(a_ch - 128) < 10) & (np.abs(b_ch - 128) < 14) & (exg < 10)
        )
        fg_raw = (((sat > 38) | (l_ch < 175)) & (~neutral_gray_shadow)).astype(np.uint8)
        fg_raw = cv2.morphologyEx(fg_raw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        fg_mask = _keep_main_components(fg_raw, min_area_ratio=0.01)

        # Green healthy tissue inside isolated leaf
        green_mask = ((hue >= 27) & (hue <= 92) & (sat >= 38) & (exg > 8)).astype(np.uint8) & fg_mask
        lesion_raw = (fg_mask & (~green_mask.astype(bool))).astype(np.uint8)
        lesion_raw = cv2.morphologyEx(lesion_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        lesion_mask = _keep_main_components(lesion_raw, min_area_ratio=0.0005)
    else:
        # Field images: crisp green vegetation mask (excludes dull soil, mud, and water)
        green_mask = (
            (hue >= 28) & (hue <= 94) & (sat >= 42) & (val >= 38) & (exg > 16)
        ).astype(np.uint8)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        green_mask = _keep_main_components(green_mask, min_area_ratio=0.005)

        # Tight leaf neighborhood keeps lesion detection anchored to leaves rather than adjacent soil
        leaf_neighborhood = cv2.dilate(green_mask, np.ones((11, 11), np.uint8), iterations=1)

        # Warm brown / tan / yellow-orange lesions (Brown Spot, Leaf Blast, Blight margins, Tungro)
        brown_yellow_lesion = (
            (hue >= 4) & (hue <= 28) & (sat >= 55) & (val >= 45) & ((a_ch >= 127) | (b_ch >= 142))
        )
        # Dark necrotic centers inside lesions
        dark_necrotic = (val < 80) & (sat >= 35) & (a_ch >= 128) & (exg < 4)
        # Pale/white scraped tissue (Rice Hispa) or bleached blight streaks on leaves
        white_lesion = (sat < 95) & (val > 185) & (l_ch > 182) & (exg < 45)

        lesion_raw = (
            (brown_yellow_lesion | dark_necrotic | white_lesion)
            & leaf_neighborhood.astype(bool)
        ).astype(np.uint8)
        lesion_raw = cv2.morphologyEx(lesion_raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        lesion_raw = cv2.morphologyEx(lesion_raw, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        lesion_mask = _keep_main_components(lesion_raw, min_area_ratio=0.0008)

        # Tungro exhibits large yellow-orange leaves that may extend beyond green blades
        if class_name == "tungro":
            tungro_yellow = (
                (hue >= 14) & (hue <= 29) & (sat >= 80) & (val >= 85) & (b_ch >= 150)
            ).astype(np.uint8)
            tungro_yellow = _keep_main_components(tungro_yellow, min_area_ratio=0.003)
            lesion_mask = np.clip(lesion_mask | tungro_yellow, 0, 1).astype(np.uint8)

        fg_mask = np.clip(green_mask | lesion_mask, 0, 1).astype(np.uint8)

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[fg_mask == 1] = 1

    # Class prior: Healthy Rice Leaf images should have zero diseased lesion pixels
    if class_name == "Healthy Rice Leaf":
        return mask

    mask[lesion_mask == 1] = 2
    return mask


def colorize_mask(mask: np.ndarray, palette: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Convert a 2D class-index mask into an RGB visualization."""
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for class_id, color in palette.items():
        rgb[mask == class_id] = color
    return rgb


def overlay_mask_on_image(
    rgb_image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.48,
) -> np.ndarray:
    """Overlay healthy (green) and diseased (red) segmentation regions on an RGB image."""
    overlay = rgb_image.copy()
    healthy = mask == 1
    lesion = mask == 2
    overlay[healthy] = (0, 200, 90)
    overlay[lesion] = (240, 50, 50)
    blended = cv2.addWeighted(rgb_image, 1.0 - alpha, overlay, alpha, 0)
    bg = mask == 0
    blended[bg] = rgb_image[bg]
    return blended
