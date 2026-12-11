"""Matplotlib visualization helpers for dataset inspection and training curves."""

import random
from typing import List, Optional

import matplotlib.pyplot as plt
import torch
from torch import nn


def plot_transformed_images(
    dataloader: torch.utils.data.DataLoader,
    class_names: List[str],
    n: int = 3,
    seed: Optional[int] = None,
) -> None:
    if seed is not None:
        random.seed(seed)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    batch = next(iter(dataloader))
    images, labels = batch[:2]

    batch_size = images.shape[0]
    n = min(n, batch_size)
    indices = random.sample(range(batch_size), n)

    for idx in indices:
        img = images[idx]
        label = labels[idx]

        img_unnormalized = (img * std + mean).permute(1, 2, 0).clamp(0, 1)

        plt.figure(figsize=(12, 7))
        plt.imshow(img_unnormalized)
        plt.title(class_names[label])
        plt.axis("off")


def plot_loss_curves(model_results: dict) -> None:
    """Plot training (and optional test) loss and accuracy curves."""
    epochs = range(len(model_results["train_loss"]))

    train_loss = model_results["train_loss"]
    train_acc = model_results["train_acc"]
    test_loss = model_results.get("test_loss")
    test_acc = model_results.get("test_acc")

    plt.figure(figsize=(15, 7))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_loss, label="Train loss")
    if test_loss is not None:
        plt.plot(epochs, test_loss, label="Test loss")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_acc, label="Train acc")
    if test_acc is not None:
        plt.plot(epochs, test_acc, label="Test acc")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.legend()

    plt.show()


def pred_and_plot_images(
    model: nn.Module,
    dataset: torch.utils.data.Dataset,
    class_names: List[str],
    device: torch.device,
    n: int = 5,
    seed: Optional[int] = None,
) -> None:
    """Predict on random images from a dataset and plot predicted vs. true labels."""
    if seed is not None:
        random.seed(seed)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

    random_indices = random.sample(range(len(dataset)), k=min(n, len(dataset)))

    model.eval()
    with torch.inference_mode():
        for i in random_indices:
            sample = dataset[i]
            X, y = sample[0], sample[1]
            X = X.to(device)

            y_pred = model(X.unsqueeze(0))
            pred_class_idx = torch.argmax(y_pred, dim=1).item()
            probs = torch.softmax(y_pred, dim=1)

            pred_prob = probs.max(dim=1).values.item()
            pred_class = class_names[pred_class_idx]
            true_class = class_names[y]

            title = f"True: {true_class}\nPred: {pred_class} ({pred_prob:.2%})"
            img_unnormalized = (X * std + mean).permute(1, 2, 0).clamp(0, 1).cpu()

            plt.figure(figsize=(12, 7))
            plt.imshow(img_unnormalized)
            plt.title(title, color="green" if true_class == pred_class else "red")
            plt.axis("off")
