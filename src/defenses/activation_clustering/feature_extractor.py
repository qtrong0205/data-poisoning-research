import torch
import torch.nn.functional as F


@torch.inference_mode()
def extract_activations(model, loader, device, layer="pooled_features"):
    """Extract pooled MobileNet features or logits with stable sample IDs.

    Returns (features, labels, sample_ids), preserving loader order.
    The caller must use an unshuffled loader and a non-augmenting transform.
    """
    if layer not in {"pooled_features", "logits"}:
        raise ValueError(
            f"Unsupported activation layer {layer!r}; choose pooled_features or logits"
        )
    model.eval()
    all_features, all_labels, all_ids = [], [], []
    for batch in loader:
        # LabelFlippingDataset emits (image, label, sample_id, is_poisoned),
        # while BackdoorDataset emits the first three fields only.
        images, labels, sample_ids = batch[:3]
        images = images.to(device, non_blocking=True)
        if layer == "pooled_features":
            if not hasattr(model, "features"):
                raise TypeError("pooled_features requires a model with .features")
            activations = F.adaptive_avg_pool2d(model.features(images), (1, 1)).flatten(1)
        else:
            activations = model(images)
        all_features.append(activations.detach().cpu())
        all_labels.append(torch.as_tensor(labels).detach().cpu())
        all_ids.extend(str(sample_id) for sample_id in sample_ids)

    if not all_features:
        raise ValueError("Cannot extract activations from an empty loader")
    return (
        torch.cat(all_features).numpy(),
        torch.cat(all_labels).numpy(),
        all_ids,
    )
