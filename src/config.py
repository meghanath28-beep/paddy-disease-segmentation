"""Central configuration for the Paddy Plant Disease Segmentation project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTERNAL_DATASET_DIR = Path(r"C:\Users\naray\Downloads\main dataset\main dataset\main dataset")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEFAULT_DATASET_DIR = RAW_DATA_DIR if RAW_DATA_DIR.exists() else EXTERNAL_DATASET_DIR
MASKS_DIR = DATA_DIR / "masks"
PREVIEWS_DIR = DATA_DIR / "previews"
MANIFEST_PATH = DATA_DIR / "manifest.csv"

MODELS_DIR = PROJECT_ROOT / "models"
UNET_MODEL_PATH = MODELS_DIR / "paddy_unet.keras"
CLS_MODEL_PATH = MODELS_DIR / "paddy_classifier.keras"
SEG_METRICS_PATH = MODELS_DIR / "seg_metrics.json"
CLS_METRICS_PATH = MODELS_DIR / "cls_metrics.json"

IMG_SIZE = (224, 224)
SEG_NUM_CLASSES = 3  # 0: Background, 1: Healthy Leaf, 2: Diseased Lesion
SEG_CLASS_NAMES = ["Background", "Healthy Leaf", "Diseased Lesion"]
SEG_PALETTE_RGB = {
    0: (25, 28, 36),      # Background (slate dark)
    1: (46, 184, 92),     # Healthy Leaf (emerald green)
    2: (239, 68, 68),     # Diseased Lesion (crimson red)
}

RANDOM_SEED = 42
VAL_SPLIT = 0.20

DISEASE_CLASSES = [
    "Bacterial Leaf Blight",
    "Healthy Rice Leaf",
    "Leaf Blast",
    "Leaf smut",
    "Rice Hispa",
    "brown spot",
    "tungro",
]

DISEASE_DISPLAY_NAMES = {
    "Bacterial Leaf Blight": "Bacterial Leaf Blight",
    "brown spot": "Brown Spot",
    "Healthy Rice Leaf": "Healthy Rice Leaf",
    "Leaf Blast": "Leaf Blast",
    "Leaf smut": "Leaf Smut",
    "Rice Hispa": "Rice Hispa",
    "tungro": "Rice Tungro",
}

DISEASE_INFO = {
    "Bacterial Leaf Blight": {
        "cause": "Xanthomonas oryzae pv. oryzae (bacteria)",
        "symptoms": "Water-soaked yellowish stripes along leaf margins that turn pale yellow to white and dry out.",
        "management": "Use resistant varieties, avoid excess nitrogen fertilizer, ensure proper field drainage, and remove infected stubble.",
    },
    "brown spot": {
        "cause": "Bipolaris oryzae (fungus)",
        "symptoms": "Circular to oval dark-brown spots with light-brown/gray centers and yellow halos on leaves.",
        "management": "Apply balanced potassium and silicon nutrition, treat seeds with recommended fungicides, and improve soil fertility.",
    },
    "Healthy Rice Leaf": {
        "cause": "No pathogen detected",
        "symptoms": "Uniform green lamina without necrotic spots, chlorotic streaks, or pest scraping.",
        "management": "Maintain regular irrigation, balanced NPK fertilization, and routine field scouting.",
    },
    "Leaf Blast": {
        "cause": "Magnaporthe oryzae (fungus)",
        "symptoms": "Spindle-shaped lesions with whitish/gray centers and dark reddish-brown borders.",
        "management": "Avoid excessive nitrogen, maintain continuous flood water where feasible, and apply recommended blast fungicides early.",
    },
    "Leaf smut": {
        "cause": "Entyloma oryzae (fungus)",
        "symptoms": "Small, slightly raised, angular black spots scattered on both sides of the leaf blade.",
        "management": "Usually minor; practice clean cultivation, crop residue removal, and balanced fertilization.",
    },
    "Rice Hispa": {
        "cause": "Dicladispa armigera (insect pest)",
        "symptoms": "White parallel translucent streaks along the leaf blade caused by adult beetles scraping green tissue.",
        "management": "Clip heavily infested leaf tips before transplanting, avoid over-fertilization, and use IPM pest control when thresholds exceed.",
    },
    "tungro": {
        "cause": "Rice tungro bacilliform & spherical viruses (transmitted by green leafhoppers)",
        "symptoms": "Yellow to yellow-orange leaf discoloration starting from leaf tips, accompanied by stunted growth.",
        "management": "Control green leafhopper vectors early, rogue infected plants, plant resistant varieties, and synchronize planting.",
    },
}
