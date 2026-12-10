from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import torch

from demo.config import CHECKPOINTS, DEVICE_PREFERENCE, NUM_CLASSES
from demo.core.cloud_storage import ensure_checkpoint_path
from demo.core.project_adapter import load_model_builder


def get_device() -> torch.device:
    if DEVICE_PREFERENCE == "cpu":
        return torch.device("cpu")
    if DEVICE_PREFERENCE == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("DEMO_DEVICE=cuda nhưng CUDA không khả dụng.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "weights"):
            value = checkpoint.get(key)
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
        if checkpoint and all(torch.is_tensor(v) for v in checkpoint.values()):
            return checkpoint
    raise ValueError(
        "Không tìm thấy state_dict trong checkpoint. Hỗ trợ: state_dict, "
        "model_state_dict, model, net, weights hoặc state_dict thuần."
    )


def _normalize_state_keys(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        new_key = key
        for prefix in ("module.", "model."):
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
        cleaned[new_key] = value
    return cleaned


@lru_cache(maxsize=8)
def load_model_from_path(checkpoint_str: str):
    checkpoint_path = Path(checkpoint_str)
    if not checkpoint_path.exists():
        try:
            checkpoint_path = ensure_checkpoint_path(checkpoint_path)
        except ValueError:
            # Custom checkpoint path outside RESULTS_DATA_ROOT; fall through to existence check.
            pass
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")

    device = get_device()
    build_model = load_model_builder()
    try:
        model = build_model(num_classes=NUM_CLASSES, device=device, pretrained=False)
    except TypeError:
        try:
            model = build_model(num_classes=NUM_CLASSES, device=device)
        except TypeError:
            model = build_model(num_classes=NUM_CLASSES)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before weights_only
        checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = _normalize_state_keys(_extract_state_dict(checkpoint))
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint '{checkpoint_path.name}' không khớp kiến trúc build_model(). "
            "Kiểm tra đúng checkpoint và model_builder của project.\n" + str(exc)
        ) from exc
    model.to(device)
    model.eval()
    return model, device


def load_model(model_key: str):
    if model_key not in CHECKPOINTS:
        raise KeyError(f"Model không hợp lệ: {model_key}")
    return load_model_from_path(str(Path(CHECKPOINTS[model_key]).resolve()))
