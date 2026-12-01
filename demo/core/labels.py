import json
from pathlib import Path
from demo.config import CLASS_MAPPING_PATH, NUM_CLASSES


def load_class_names():
    path = Path(CLASS_MAPPING_PATH)
    if not path.exists():
        return {i: f"Class {i}" for i in range(NUM_CLASSES)}, None
    with path.open("r", encoding="utf-8") as f:
        mapping = json.load(f)
    # class_to_idx.json is expected to map class-name -> integer index.
    if mapping and all(isinstance(v, int) for v in mapping.values()):
        return {int(v): str(k) for k, v in mapping.items()}, path
    if mapping and all(str(k).isdigit() for k in mapping):
        return {int(k): str(v) for k, v in mapping.items()}, path
    return {i: f"Class {i}" for i in range(NUM_CLASSES)}, path
