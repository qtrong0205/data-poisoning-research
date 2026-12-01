"""Adapter layer between the demo and the research repository."""
from __future__ import annotations
import importlib
import importlib.util
import sys
from pathlib import Path

from demo.config import PROJECT_ROOT, MODEL_BUILDER_MODULE, DATA_SETUP_MODULE


def ensure_project_importable() -> None:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def import_first(candidates: list[str]):
    ensure_project_importable()
    errors = []
    for module_name in candidates:
        try:
            return importlib.import_module(module_name)
        except Exception as exc:  # show every attempted module in the final error
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
    raise ImportError("Không import được module của project:\n" + "\n".join(errors))


def _load_module_from_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Không tạo được module spec từ {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _find_module_file(filename: str):
    # Search only source-code locations; avoid walking dataset/result folders.
    roots = [PROJECT_ROOT / "src", PROJECT_ROOT / ""]
    for root in roots:
        if not root.exists():
            continue
        for path in root.rglob(filename):
            if any(part in {".venv", "venv", "__pycache__", ".git"} for part in path.parts):
                continue
            return path
    return None


def load_model_builder():
    candidates = [MODEL_BUILDER_MODULE]
    candidates += [
        "src.models.model_builder", "src.model_builder", "model_builder",
        "models.model_builder",
    ]
    try:
        module = import_first(list(dict.fromkeys(candidates)))
    except ImportError:
        file_path = _find_module_file("model_builder.py")
        if file_path is None:
            raise
        module = _load_module_from_file(file_path, "_demo_project_model_builder")
    if not hasattr(module, "build_model"):
        raise AttributeError(f"{module.__name__} không có hàm build_model()")
    return module.build_model


def load_project_transform(image_size: int, train: bool = False):
    """Use the project's transform if importable; otherwise use its documented eval pipeline."""
    candidates = [DATA_SETUP_MODULE]
    candidates += [
        "src.data.data_setup", "src.data_setup", "data_setup",
        "src.datasets.data_setup", "src.data.dataset",
    ]
    try:
        try:
            module = import_first(list(dict.fromkeys(candidates)))
        except ImportError:
            file_path = _find_module_file("data_setup.py")
            if file_path is None:
                raise
            module = _load_module_from_file(file_path, "_demo_project_data_setup")
        fn = getattr(module, "create_transform", None)
        if fn is not None:
            try:
                return fn(size=image_size, train=train)
            except TypeError:
                try:
                    return fn(image_size, train)
                except TypeError:
                    return fn(image_size)
    except Exception:
        pass

    # Fallback follows the transform described in the project's shared code:
    # Resize -> ToTensor -> ImageNet normalization. This is inference-only.
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
