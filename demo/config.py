"""Central configuration for the Streamlit demo.

Adjust these paths to match the root of the data-poisoning-research repository.
All paths are resolved relative to PROJECT_ROOT unless absolute.
"""
from pathlib import Path
import os

DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.getenv("POISONING_PROJECT_ROOT", DEMO_DIR.parent)).resolve()

# Existing project modules. If the actual package path differs, set the matching
# environment variable or edit these values once here (not in individual pages).
MODEL_BUILDER_MODULE = os.getenv("MODEL_BUILDER_MODULE", "src.models.model_builder")
DATA_SETUP_MODULE = os.getenv("DATA_SETUP_MODULE", "src.data.data_setup")

NUM_CLASSES = 38
IMAGE_SIZE = int(os.getenv("DEMO_IMAGE_SIZE", "224"))
DEVICE_PREFERENCE = os.getenv("DEMO_DEVICE", "auto")  # auto | cpu | cuda

CLASS_MAPPING_PATH = PROJECT_ROOT / "data" / "splits" / "class_to_idx.json"
CHECKPOINTS = {
    "baseline": PROJECT_ROOT / "results" / "baseline" / "demo_checkpoint" / "baseline_seed_42.pth",
    "backdoor": PROJECT_ROOT / "results" / "backdoor" / "demo_checkpoint" / "backdoor_20_seed_42.pth",
    "label_flipping": PROJECT_ROOT / "results" / "label_flipping" / "demo_checkpoint" / "label_flipping_20_seed_42.pth",
}

# Results root: change if your results are stored elsewhere.
RESULTS_ROOTS = [
    PROJECT_ROOT / "results" / "baseline" / "analysis",
    PROJECT_ROOT / "results" / "label_flipping" / "analysis",
    PROJECT_ROOT / "results" / "backdoor",
    PROJECT_ROOT / "results" / "defense",
    PROJECT_ROOT / "results" / "defenses",
]
# Thư mục kết quả bổ sung (vd. dữ liệu mẫu để xem thử giao diện), ngăn cách bằng ":" (Linux/macOS) hoặc ";" (Windows).
RESULTS_ROOTS += [Path(p) for p in os.getenv("DEMO_EXTRA_RESULTS_ROOTS", "").split(os.pathsep) if p.strip()]

# Backdoor demo trigger. These match the currently described default experiment.
TRIGGER_SIZE = 16
TRIGGER_POSITION = "bottom_right"  # bottom_right | top_left | center
TRIGGER_COLOR = (255, 255, 255)

# Analysis registry: extend by adding a module under demo/analysis and registering it.
LOSS_BASED_FILTERING_DIR = PROJECT_ROOT / "results" / "defenses" / "loss-based_filtering"

DEFENSE_PIPELINES = {
    "loss_based_filtering": {
        "label": "Loss-based Filtering",
        "result_dir_candidates": ["loss-based_filtering", "loss_based_filtering", "loss_filtering", "LBF"],
    },
    "activation_clustering": {
        "label": "Activation Clustering",
        "result_dir_candidates": ["activation_clustering", "AC"],
    },
}
