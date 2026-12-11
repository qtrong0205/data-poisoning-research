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
    "src.models.baseline.model_builder"
)

DATA_SETUP_MODULE = os.getenv(
    "DATA_SETUP_MODULE",
    "src.data.loading.data_setup"
)

NUM_CLASSES = 38

IMAGE_SIZE = int(os.getenv("DEMO_IMAGE_SIZE", "224"))

DEVICE_PREFERENCE = os.getenv(
    "DEMO_DEVICE",
    "auto"
)

# Object key in Cloudflare R2.
CLASS_MAPPING_R2_KEY = "data/splits/class_to_idx.json"

# Prefix containing all experiment results.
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

RESULTS_ROOTS = [
    RESULTS_DATA_ROOT / "baseline" / "analysis",
    RESULTS_DATA_ROOT / "label_flipping" / "analysis",
    RESULTS_DATA_ROOT / "backdoor",
    RESULTS_DATA_ROOT / "defense",
    RESULTS_DATA_ROOT / "defenses",
]

# Additional result directories.
RESULTS_ROOTS += [
    Path(p)
    for p in os.getenv(
        "DEMO_EXTRA_RESULTS_ROOTS", ""
    ).split(os.pathsep)
    if p.strip()
]

TRIGGER_SIZE = 16

TRIGGER_POSITION = "bottom_right"

TRIGGER_COLOR = (255, 255, 255)

LOSS_BASED_FILTERING_DIR = (
    RESULTS_DATA_ROOT
    / "defenses"
    / "loss-based_filtering"
)

ACTIVATION_CLUSTERING_DIR = (
    RESULTS_DATA_ROOT
    / "defenses"
    / "activation_clustering"
)

ACTIVATION_CLUSTERING_R2_PREFIX = (
    RESULTS_R2_PREFIX.rstrip("/")
    + "/defenses/activation_clustering"
)

ACTIVATION_CLUSTERING_CHECKPOINTS = {
    "eac3_rate_0.05_seed_42": (
        ACTIVATION_CLUSTERING_DIR
        / "E-AC3"
        / "E-BD1_rate_0.05_size_16_bottom_right_seed_42_recovery"
        / "checkpoint"
        / "recovered_model.pth"
    ),
    "eac3_rate_0.20_seed_42": (
        ACTIVATION_CLUSTERING_DIR
        / "E-AC3"
        / "E-BD1_rate_0.20_size_16_bottom_right_seed_42_recovery"
        / "checkpoint"
        / "recovered_model.pth"
    ),
    "eac4_rate_0.05_seed_42": (
        ACTIVATION_CLUSTERING_DIR
        / "E-AC4"
        / "E-BD4_rate_0.05_size_16_bottom_right_seed_42_recovery"
        / "checkpoint"
        / "recovered_model.pth"
    ),
}

# Heavy per-sample/image artifacts in activation_clustering that are fetched
# directly from Cloudflare R2 on demand (via ensure_result_path) rather than
# blocking initial container startup during bulk sync.
R2_DEFERRED_RESULT_FILENAMES = (
    "sample_results.csv",
    "detection_samples_with_class.csv",
    "asr_test_manifest.csv",
    "clean_predictions.csv",
    "asr_predictions.csv",
    "pca_target_class.png",
)

DEFENSE_PIPELINES = {
    "loss_based_filtering": {
        "label": "Loss-based Filtering",
        "result_dir_candidates": [
            "loss-based_filtering",
            "loss_based_filtering",
            "loss_filtering",
            "LBF",
        ],
    },

    "activation_clustering": {
        "label": "Activation Clustering",
        "result_dir_candidates": [
            "activation_clustering",
            "AC",
        ],
    },
}
