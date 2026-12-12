"""Build, fine-tune, evaluate, save and load the three pneumonia classifiers."""

import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from chest_xray_xai import SEED
from chest_xray_xai.data import normalise

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

ARCHITECTURES = ["vgg16", "densenet121", "efficientnet_b0"]
MODEL_LABELS = {"vgg16": "VGG16", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0"}
"""Display names for figures and tables."""

LEARNING_RATES = {"vgg16": 5e-6, "densenet121": 1e-4, "efficientnet_b0": 1e-4}
"""AdamW learning rates: lower for VGG16, which has no batch normalisation to stabilise fine-tuning."""

THRESHOLD = 0.5
"""Decision threshold on P(Pneumonia), fixed (not tuned on validation)."""


def device() -> torch.device:
    """Return the first CUDA GPU if there is one, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy and PyTorch, and make cuDNN pick deterministic kernels."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """ImageNet-pretrained network with its last layer replaced by a two-class layer (Normal, Pneumonia).

    Args:
        name: One of :data:`ARCHITECTURES`: VGG16 (Simonyan & Zisserman, 2015), DenseNet-121
            (Huang et al., 2017) or EfficientNet-B0 (Tan & Le, 2019).
        pretrained: Start from the torchvision ImageNet weights.
    """
    if name == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 2)
    elif name == "densenet121":
        model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        model.classifier = nn.Linear(model.classifier.in_features, 2)
    elif name == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        )
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    else:
        raise ValueError(f"unknown architecture {name!r}")
    return model


def class_weights(targets: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights per class (n / (2 * n_class)), so both classes count equally in the loss."""
    counts = np.bincount(targets, minlength=2)
    return torch.tensor(len(targets) / (2 * counts), dtype=torch.float32)


def _run_epoch(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, optimiser: torch.optim.Optimizer | None
) -> tuple[float, np.ndarray, np.ndarray]:
    """One pass over ``loader``; trains if an optimiser is given.

    Returns:
        Mean loss, targets and P(Pneumonia) per image.
    """
    model.train(optimiser is not None)
    total_loss, targets, probabilities = 0.0, [], []
    with torch.set_grad_enabled(optimiser is not None):
        for inputs, batch_targets in loader:
            inputs, batch_targets = inputs.to(device()), batch_targets.to(device())
            with torch.autocast(device().type, dtype=torch.bfloat16):
                outputs = model(inputs)
            loss = loss_fn(outputs.float(), batch_targets)
            if optimiser is not None:
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            total_loss += loss.item() * len(batch_targets)
            targets.append(batch_targets.cpu())
            probabilities.append(torch.softmax(outputs.float(), dim=1)[:, 1].detach().cpu())
    targets, probabilities = torch.cat(targets).numpy(), torch.cat(probabilities).numpy()
    return total_loss / len(targets), targets, probabilities


def train(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    weights: torch.Tensor,
    learning_rate: float,
    epochs: int = 15,
    patience: int = 4,
) -> tuple[nn.Module, pd.DataFrame]:
    """Fine-tune all layers with AdamW and class-weighted cross-entropy.

    The weights of the epoch with the lowest validation loss are kept; training stops early when
    the validation loss has not improved for ``patience`` epochs.

    Args:
        model: Network on :func:`device`.
        train_loader: Augmented training batches.
        validation_loader: Validation batches, used only for model selection.
        weights: Class weights from :func:`class_weights`.
        learning_rate: AdamW learning rate.
        epochs: Maximum passes over the training data.
        patience: Epochs without improvement before stopping.

    Returns:
        The model with the best weights loaded (evaluation mode), and a per-epoch history: ``epoch``,
        ``train_loss``, ``validation_loss``, ``train_f1``, ``validation_f1`` (threshold 0.5) and ``seconds``.
    """
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device()))
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    history, best_loss, best_state, since_best = [], float("inf"), None, 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_loss, train_y, train_p = _run_epoch(model, train_loader, loss_fn, optimiser)
        validation_loss, validation_y, validation_p = _run_epoch(model, validation_loader, loss_fn, None)
        history.append(
            (
                epoch,
                train_loss,
                validation_loss,
                f1_score(train_y, train_p >= THRESHOLD),
                f1_score(validation_y, validation_p >= THRESHOLD),
                time.perf_counter() - start,
            )
        )
        if validation_loss < best_loss:
            best_loss, best_state, since_best = validation_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    columns = ["epoch", "train_loss", "validation_loss", "train_f1", "validation_f1", "seconds"]
    return model, pd.DataFrame(history, columns=columns)


@torch.no_grad()
def predict_proba(model: nn.Module, images: torch.Tensor, batch_size: int = 64) -> np.ndarray:
    """Return P(Pneumonia) per image for grey ``uint8`` images, shape (n,)."""
    model.eval()
    probabilities = []
    for batch in images.split(batch_size):
        with torch.autocast(device().type, dtype=torch.bfloat16):
            logits = model(normalise(batch.to(device())))
        probabilities.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu())
    return torch.cat(probabilities).numpy()


def checkpoint_path(name: str) -> Path:
    """Checkpoint file of one architecture: weights and training history (``models/`` is gitignored)."""
    return MODEL_DIR / f"cxr_{name}.pt"


def save_checkpoint(name: str, model: nn.Module, history: pd.DataFrame) -> None:
    """Save the ``state_dict`` and the training history."""
    MODEL_DIR.mkdir(exist_ok=True)
    payload = {"state_dict": model.state_dict(), "history": history.to_dict("list")}
    torch.save(payload, checkpoint_path(name))


def load_checkpoint(name: str) -> tuple[nn.Module, pd.DataFrame]:
    """Rebuild a trained classifier (evaluation mode, on :func:`device`) with its training history."""
    payload = torch.load(checkpoint_path(name), map_location="cpu", weights_only=True)
    model = build_model(name, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    return model.to(device()).eval(), pd.DataFrame(payload["history"])


def randomise_top_layers(model: nn.Module, name: str, seed: int = SEED) -> nn.Module:
    """Re-initialise the last convolutional stage and the classifier, in place.

    Used for the model-randomisation sanity check (Adebayo et al., 2018): an explanation that
    reflects what the model learned should change when these weights are replaced.
    """
    if name == "vgg16":
        top = [*model.features[24:], model.classifier]
    elif name == "densenet121":
        top = [model.features.denseblock4, model.features.norm5, model.classifier]
    else:
        top = [*model.features[7:], model.classifier]
    torch.manual_seed(seed)
    for part in top:
        for layer in part.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
    return model
