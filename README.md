# Paddy Plant Disease Segmentation & Diagnosis

End-to-end **Python + TensorFlow CNN + Streamlit** project for **pixel-level segmentation** and **disease classification** of paddy (rice) leaf diseases.

## Dataset
Trained on all **458 `.jpg` images** across **7 classes**:
- `Bacterial Leaf Blight` (57)
- `brown spot` (75)
- `Healthy Rice Leaf` (99)
- `Leaf Blast` (60)
- `Leaf smut` (40)
- `Rice Hispa` (86)
- `tungro` (41)

Because the source dataset contains class-labeled images without pixel masks, `src/pseudo_masks.py` generates 3-class leaf & lesion pseudo-masks (`0 = Background`, `1 = Healthy Leaf`, `2 = Diseased Lesion`) using Excess Green (`ExG`), HSV, and CIE LAB color/morphology segmentation, and trains:
1. **U-Net Segmentation CNN** (`models/paddy_unet.keras`) with Weighted Cross-Entropy + Soft Dice Loss and `MeanIoUSparse`.
2. **MobileNetV2 Disease Classifier CNN** (`models/paddy_classifier.keras`) with class-balanced two-stage fine-tuning.

## Run the Streamlit App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

## Retrain Models
```powershell
.\.venv\Scripts\python.exe -m src.train
```
