from __future__ import annotations
import torch
from PIL import Image

from demo.config import IMAGE_SIZE
from demo.core.model_loader import load_model, load_model_from_path
from demo.core.project_adapter import load_project_transform


def _run_model_inference(image: Image.Image, model, device, top_k: int = 5):
    transform = load_project_transform(IMAGE_SIZE, train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]
        k = min(top_k, probabilities.numel())
        values, indices = torch.topk(probabilities, k=k)
    return [
        {"class_idx": int(idx), "confidence": float(prob), "logit": None}
        for prob, idx in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]


def predict_image(image: Image.Image, model_key: str, top_k: int = 5):
    model, device = load_model(model_key)
    return _run_model_inference(image, model, device, top_k=top_k)


def predict_image_from_path(image: Image.Image, checkpoint_path, top_k: int = 5):
    model, device = load_model_from_path(str(checkpoint_path))
    return _run_model_inference(image, model, device, top_k=top_k)
