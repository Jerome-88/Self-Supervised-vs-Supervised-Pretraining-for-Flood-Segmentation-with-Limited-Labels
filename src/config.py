from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_PAREPARE_NAME = "Flood Amateur Video for Semantic Segmentation Dataset"
PAREPARE_RAW = ROOT / _PAREPARE_NAME / _PAREPARE_NAME / "flood_dataset"
KAGGLE_RAW = ROOT / "Flood Area Segmentation faizalkarim"
PAREPARE_IMG_DIR = PAREPARE_RAW / "images"
PAREPARE_ANN_DIR = PAREPARE_RAW / "annotations"
KAGGLE_IMG_DIR = KAGGLE_RAW / "Image"
KAGGLE_MASK_DIR = KAGGLE_RAW / "Mask"

PROCESSED = ROOT / "data" / "processed"
METADATA = PROCESSED / "metadata.csv"
PALETTE_JSON = PROCESSED / "palette.json"
CONFIGS = ROOT / "configs"
CKPT = ROOT / "checkpoints"
CURVES = ROOT / "logs" / "curves"
TUNING = ROOT / "logs" / "tuning"
RESULTS = ROOT / "results"
RESULTS_CSV = RESULTS / "results.csv"
TUNING_CSV = TUNING / "tuning_log.csv"
HPARAMS_FINAL = CONFIGS / "hparams_final.json"
ENV = ROOT / "env"

for d in [PROCESSED, CONFIGS, CKPT, CURVES, TUNING, RESULTS, ENV]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
FOLDS = [0, 1, 2]
LABEL_FRACS = [0.10, 1.00]

IMG_SIZE = 320
DINO_SIZE = 322
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

FLOOD_RGB = (51, 221, 255)
KNOWN_COLORS = {
    "flood": (51, 221, 255),
    "building": (250, 50, 83),
    "vehicle": (255, 96, 55),
    "person": (92, 179, 162),
}

BATCH = 8
MAX_STEPS = 8000
TUNE_STEPS = 4000
VAL_EVERY = 200
PATIENCE = 8
WARMUP = 200
THRESHOLD = 0.5

DEFAULT_HP = {"lr": 3e-4, "enc_ratio": 1.0, "wd": 1e-4, "dice_w": 0.5, "decoder": "sedang"}

MODELS = {
    "M1": ("unet-r18", "scratch"),
    "M2": ("unet-r18", "imagenet"),
    "M3": ("unet-r18", "byol"),
    "M4": ("dinov2-s", "frozen"),
    "ML1": ("rf-slic", "none"),
}


def run_id(model, init, fold, frac, seed=SEED):
    return f"{model}_{init}_f{fold}_p{int(round(frac * 100))}_s{seed}"
