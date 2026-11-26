"""End-to-end training pipeline for Paddy Leaf Disease Segmentation & Classification."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf

from src.config import (
    CLS_METRICS_PATH,
    CLS_MODEL_PATH,
    DATA_DIR,
    DEFAULT_DATASET_DIR,
    DISEASE_CLASSES,
    IMG_SIZE,
    MANIFEST_PATH,
    MASKS_DIR,
    MODELS_DIR,
    PREVIEWS_DIR,
    RANDOM_SEED,
    SEG_CLASS_NAMES,
    SEG_METRICS_PATH,
    SEG_NUM_CLASSES,
    SEG_PALETTE_RGB,
    UNET_MODEL_PATH,
    VAL_SPLIT,
)
from src.models import (
    MeanIoUSparse,
    build_classifier_model,
    build_unet_segmentation_model,
    weighted_dice_ce_loss,
)
from src.pseudo_masks import colorize_mask, generate_pseudo_mask, overlay_mask_on_image

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def prepare_dataset(dataset_dir: Path) -> pd.DataFrame:
    """Scan all dataset images, generate 3-class pseudo-masks, and save manifest."""
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEWS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    class_to_idx = {name: i for i, name in enumerate(DISEASE_CLASSES)}

    for class_name in DISEASE_CLASSES:
        class_dir = dataset_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class folder missing: {class_dir}")

        mask_class_dir = MASKS_DIR / class_name
        mask_class_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS
        )

        for idx, img_path in enumerate(image_files):
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue

            # Generate mask at 448x448 for crisp lesion boundaries, then store at IMG_SIZE
            bgr_work = cv2.resize(bgr, (448, 448), interpolation=cv2.INTER_AREA)
            mask_work = generate_pseudo_mask(bgr_work, class_name=class_name)
            mask_resized = cv2.resize(mask_work, IMG_SIZE, interpolation=cv2.INTER_NEAREST)

            mask_path = mask_class_dir / f"{img_path.stem}.png"
            cv2.imwrite(str(mask_path), mask_resized)

            total_px = float(mask_resized.size)
            bg_pct = float(np.sum(mask_resized == 0)) / total_px * 100.0
            healthy_pct = float(np.sum(mask_resized == 1)) / total_px * 100.0
            lesion_pct = float(np.sum(mask_resized == 2)) / total_px * 100.0

            records.append(
                {
                    "image_path": str(img_path),
                    "mask_path": str(mask_path),
                    "class_name": class_name,
                    "class_idx": class_to_idx[class_name],
                    "bg_pct": round(bg_pct, 2),
                    "healthy_pct": round(healthy_pct, 2),
                    "lesion_pct": round(lesion_pct, 2),
                }
            )

            # Save 2 visual previews per class for inspection
            if idx < 2:
                rgb_small = cv2.cvtColor(
                    cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
                )
                mask_rgb = colorize_mask(mask_resized, SEG_PALETTE_RGB)
                overlay = overlay_mask_on_image(rgb_small, mask_resized)
                panel = np.hstack([rgb_small, mask_rgb, overlay])
                preview_path = PREVIEWS_DIR / f"{class_name.replace(' ', '_')}_{idx + 1}.png"
                cv2.imwrite(str(preview_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))

    df = pd.DataFrame(records)
    train_idx, val_idx = train_test_split(
        df.index,
        test_size=VAL_SPLIT,
        stratify=df["class_idx"],
        random_state=RANDOM_SEED,
    )
    df["split"] = "train"
    df.loc[val_idx, "split"] = "val"
    df.to_csv(MANIFEST_PATH, index=False)
    return df


def load_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load resized RGB images [0, 1], sparse masks (H, W, 1), and class labels."""
    n = len(df)
    images = np.zeros((n, IMG_SIZE[1], IMG_SIZE[0], 3), dtype=np.float32)
    masks = np.zeros((n, IMG_SIZE[1], IMG_SIZE[0], 1), dtype=np.uint8)
    labels = df["class_idx"].to_numpy(dtype=np.int32)

    for i, row in enumerate(df.itertuples(index=False)):
        bgr = cv2.imread(row.image_path)
        rgb = cv2.cvtColor(cv2.resize(bgr, IMG_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        images[i] = rgb / 255.0

        mask = cv2.imread(row.mask_path, cv2.IMREAD_GRAYSCALE)
        masks[i, :, :, 0] = mask

    return images, masks, labels


def augment_seg_sample(image: tf.Tensor, mask: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Synchronized geometric augmentation for image + segmentation mask."""
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
        mask = tf.image.flip_up_down(mask)
    k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    mask = tf.image.rot90(mask, k=k)
    image = tf.image.random_brightness(image, max_delta=0.08)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, mask


def augment_cls_sample(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Augment images for disease classification."""
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_up_down(image)
    k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    image = tf.image.random_brightness(image, max_delta=0.10)
    image = tf.image.random_contrast(image, lower=0.88, upper=1.12)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def save_training_plot(history_dict: dict, metric_key: str, title: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history_dict["loss"], label="Train Loss")
    axes[0].plot(history_dict["val_loss"], label="Val Loss")
    axes[0].set_title(f"{title} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history_dict[metric_key], label=f"Train {metric_key}")
    axes[1].plot(history_dict[f"val_{metric_key}"], label=f"Val {metric_key}")
    axes[1].set_title(f"{title} - {metric_key}")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def compute_segmentation_report(y_true: np.ndarray, y_pred_probs: np.ndarray) -> dict:
    """Compute per-class IoU, Dice, and overall pixel accuracy on validation set."""
    y_true_flat = y_true.reshape(-1)
    y_pred_flat = np.argmax(y_pred_probs, axis=-1).reshape(-1)

    pixel_acc = float(np.mean(y_true_flat == y_pred_flat))
    per_class = {}
    ious, dices = [], []

    for cid, cname in enumerate(SEG_CLASS_NAMES):
        gt = y_true_flat == cid
        pr = y_pred_flat == cid
        inter = float(np.sum(gt & pr))
        union = float(np.sum(gt | pr))
        denom_dice = float(np.sum(gt) + np.sum(pr))
        iou = inter / union if union > 0 else 0.0
        dice = (2.0 * inter) / denom_dice if denom_dice > 0 else 0.0
        per_class[cname] = {"iou": round(iou, 4), "dice": round(dice, 4)}
        ious.append(iou)
        dices.append(dice)

    return {
        "pixel_accuracy": round(pixel_acc, 4),
        "mean_iou": round(float(np.mean(ious)), 4),
        "mean_dice": round(float(np.mean(dices)), 4),
        "per_class": per_class,
    }


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(cm, cmap="Greens")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(DISEASE_CLASSES)))
    ax.set_yticks(range(len(DISEASE_CLASSES)))
    ax.set_xticklabels(DISEASE_CLASSES, rotation=35, ha="right", fontsize=8)
    ax.set_yticklabels(DISEASE_CLASSES, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Paddy Disease Classifier Confusion Matrix (Validation)")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_segmentation(
    x_train: np.ndarray,
    m_train: np.ndarray,
    x_val: np.ndarray,
    m_val: np.ndarray,
    epochs: int = 24,
    batch_size: int = 16,
) -> dict:
    """Train the TensorFlow U-Net CNN for 3-class leaf & lesion segmentation."""
    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, m_train))
        .shuffle(len(x_train), seed=RANDOM_SEED)
        .map(augment_seg_sample, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, m_val)).batch(batch_size)

    unet = build_unet_segmentation_model(
        input_shape=(IMG_SIZE[1], IMG_SIZE[0], 3),
        num_classes=SEG_NUM_CLASSES,
        base_filters=24,
    )
    unet.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=4e-4),
        loss=weighted_dice_ce_loss((0.6, 1.0, 4.0)),
        metrics=[MeanIoUSparse(num_classes=SEG_NUM_CLASSES, name="mean_iou"), "accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(UNET_MODEL_PATH),
            monitor="val_mean_iou",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_mean_iou", mode="max", patience=8, restore_best_weights=True, verbose=1
        ),
    ]

    history = unet.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks, verbose=2)

    best_unet = tf.keras.models.load_model(str(UNET_MODEL_PATH), compile=False)
    val_preds = best_unet.predict(x_val, batch_size=batch_size, verbose=0)
    report = compute_segmentation_report(m_val, val_preds)
    report["epochs_ran"] = len(history.history["loss"])
    report["train_samples"] = int(len(x_train))
    report["val_samples"] = int(len(x_val))

    save_training_plot(history.history, "mean_iou", "U-Net Segmentation CNN", MODELS_DIR / "seg_history.png")
    with open(SEG_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def train_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    head_epochs: int = 12,
    finetune_epochs: int = 16,
    batch_size: int = 16,
) -> dict:
    """Train MobileNetV2-backed 7-class CNN classifier with two-stage fine-tuning."""
    class_weights_arr = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weights = {i: float(w) for i, w in enumerate(class_weights_arr)}

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(len(x_train), seed=RANDOM_SEED)
        .map(augment_cls_sample, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val)).batch(batch_size)

    model, base_model = build_classifier_model(
        input_shape=(IMG_SIZE[1], IMG_SIZE[0], 3),
        num_classes=len(DISEASE_CLASSES),
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=head_epochs,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(CLS_MODEL_PATH),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=5, restore_best_weights=True
            ),
        ],
        verbose=2,
    )

    # Fine-tune upper convolutional blocks while keeping BatchNorm frozen
    base_model.trainable = True
    for layer in base_model.layers[:-40]:
        layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    h2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=finetune_epochs,
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                str(CLS_MODEL_PATH),
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
            ),
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", mode="max", patience=6, restore_best_weights=True, verbose=1
            ),
        ],
        verbose=2,
    )

    combined_hist = {
        k: h1.history[k] + h2.history[k] for k in ("loss", "val_loss", "accuracy", "val_accuracy")
    }
    save_training_plot(combined_hist, "accuracy", "Paddy Disease Classifier CNN", MODELS_DIR / "cls_history.png")

    best_cls = tf.keras.models.load_model(str(CLS_MODEL_PATH), compile=False)
    val_probs = best_cls.predict(x_val, batch_size=batch_size, verbose=0)
    val_preds = np.argmax(val_probs, axis=-1)

    cm = confusion_matrix(y_val, val_preds)
    save_confusion_matrix_plot(cm, MODELS_DIR / "confusion_matrix.png")

    cls_report = classification_report(
        y_val, val_preds, target_names=DISEASE_CLASSES, output_dict=True, zero_division=0
    )
    metrics_payload = {
        "val_accuracy": round(float(np.mean(val_preds == y_val)), 4),
        "macro_f1": round(float(cls_report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(cls_report["weighted avg"]["f1-score"]), 4),
        "per_class": {
            cname: {
                "precision": round(float(cls_report[cname]["precision"]), 4),
                "recall": round(float(cls_report[cname]["recall"]), 4),
                "f1": round(float(cls_report[cname]["f1-score"]), 4),
                "support": int(cls_report[cname]["support"]),
            }
            for cname in DISEASE_CLASSES
        },
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
    }
    with open(CLS_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train paddy disease segmentation & classification CNNs.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--seg-epochs", type=int, default=22)
    parser.add_argument("--cls-head-epochs", type=int, default=12)
    parser.add_argument("--cls-finetune-epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--only-seg", action="store_true", help="Train only the U-Net segmentation model.")
    parser.add_argument("--only-cls", action="store_true", help="Train only the disease classifier model.")
    args = parser.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    set_seeds(RANDOM_SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Preparing dataset and pseudo-masks from: {args.dataset_dir}")
    df = prepare_dataset(args.dataset_dir)
    print(f"Total images processed: {len(df)} | Train: {(df['split']=='train').sum()} | Val: {(df['split']=='val').sum()}")
    print(df.groupby("class_name")[["healthy_pct", "lesion_pct"]].mean().round(2))

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)

    print("[2/4] Loading tensors into memory...")
    x_train, m_train, y_train = load_arrays(train_df)
    x_val, m_val, y_val = load_arrays(val_df)

    if not args.only_cls:
        print("[3/4] Training U-Net Segmentation CNN...")
        seg_report = train_segmentation(
            x_train, m_train, x_val, m_val,
            epochs=args.seg_epochs, batch_size=args.batch_size,
        )
        print("Segmentation validation metrics:", json.dumps(seg_report, indent=2))

    if not args.only_seg:
        print("[4/4] Training 7-Class Paddy Disease Classifier CNN...")
        cls_report = train_classifier(
            x_train, y_train, x_val, y_val,
            head_epochs=args.cls_head_epochs,
            finetune_epochs=args.cls_finetune_epochs,
            batch_size=args.batch_size,
        )
        print("Classification validation metrics:", json.dumps(cls_report, indent=2))
    print("Training complete. Models saved in:", MODELS_DIR)


if __name__ == "__main__":
    main()
