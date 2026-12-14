from pathlib import Path
import os


DEMO_DIR = Path(__file__).resolve().parent

PROJECT_ROOT = Path(
    os.getenv("POISONING_PROJECT_ROOT", DEMO_DIR.parent)
).resolve()

# Root directory for downloaded data and results.
# Default is the repository root to preserve existing local paths.
DATA_ROOT = Path(
    os.getenv("POISONING_DATA_ROOT", PROJECT_ROOT)
).resolve()

# Results can be stored separately if needed.
RESULTS_DATA_ROOT = Path(
    os.getenv("POISONING_RESULTS_ROOT", DATA_ROOT / "results")
).resolve()

MODEL_BUILDER_MODULE = os.getenv(
    "MODEL_BUILDER_MODULE",
    "src.models.model_builder"
)

DATA_SETUP_MODULE = os.getenv(
    "DATA_SETUP_MODULE",
    "src.data.data_setup"
)

NUM_CLASSES = 38

IMAGE_SIZE = int(os.getenv("DEMO_IMAGE_SIZE", "224"))

DEVICE_PREFERENCE = os.getenv(
    "DEMO_DEVICE",
    "auto"
)

# Object key in Cloudflare R2.
CLASS_MAPPING_R2_KEY = "data/splits/class_to_idx.json"

# Prefix containing experiment checkpoints/artifacts in R2.
RESULTS_R2_PREFIX = "results/"

CLASS_MAPPING_PATH = (
    DATA_ROOT / "data" / "splits" / "class_to_idx.json"
)

CHECKPOINTS = {
    "baseline": (
        RESULTS_DATA_ROOT
        / "baseline"
        / "demo_checkpoint"
        / "baseline_seed_42.pth"
    ),

    "backdoor": (
        RESULTS_DATA_ROOT
        / "backdoor"
        / "demo_checkpoint"
        / "backdoor_20_seed_42.pth"
    ),

    "label_flipping": (
        RESULTS_DATA_ROOT
        / "label_flipping"
        / "demo_checkpoint"
        / "label_flipping_20_seed_42.pth"
    ),
}

TRIGGER_SIZE = 16

TRIGGER_POSITION = "bottom_right"

TRIGGER_COLOR = (255, 255, 255)
