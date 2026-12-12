"""Grad-CAM, LIME, anatomical masks and checks on the explanations of the pneumonia classifiers."""

import hashlib
import time
import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
import torch
from lime import lime_image
from scipy.stats import spearmanr
from skimage.morphology import convex_hull_image
from skimage.segmentation import slic
from torch import nn
from torch.nn import functional

from chest_xray_xai import SEED
from chest_xray_xai.data import CACHE_DIR, normalise
from chest_xray_xai.model import device

GRADCAM_LAYERS = {"vgg16": "features.29", "densenet121": "features.norm5", "efficientnet_b0": "features.8"}
"""Last convolutional stage of each network (7 x 7 or 14 x 14 maps): ReLU after conv5_3 in VGG16,
the final batch norm in DenseNet-121 (ReLU applied in ``forward``), the final conv-BN-SiLU block in
EfficientNet-B0."""


def grad_cam(model: nn.Module, name: str, image: torch.Tensor, target: int = 1) -> np.ndarray:
    """Class activation map of one image by Grad-CAM (Selvaraju et al., 2017).

    Each feature map of the layer in :data:`GRADCAM_LAYERS` is weighted by the mean gradient of
    the class logit over that map; the weighted sum is passed through a ReLU (keeps evidence for
    the class) and upsampled bilinearly to the image size.

    Args:
        model: Trained classifier in evaluation mode.
        name: Architecture key of ``model``.
        image: One grey ``uint8`` image, shape (1, H, W).
        target: Class to explain (1 = Pneumonia).

    Returns:
        Heatmap, shape (H, W), scaled to [0, 1] (all zeros if there is no positive evidence).
    """
    stored: dict[str, torch.Tensor] = {}

    def keep_output(
        _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> torch.Tensor:
        """Forward hook: keep the maps and their gradient; pass on a copy, safe from later in-place ops."""
        output.register_hook(lambda gradient: stored.update(gradient=gradient))
        stored["maps"] = output
        return output.clone()

    hook = model.get_submodule(GRADCAM_LAYERS[name]).register_forward_hook(keep_output)
    try:
        x = normalise(image.unsqueeze(0).to(device())).requires_grad_(True)
        logits = model(x)
        model.zero_grad()
        logits[0, target].backward()
    finally:
        hook.remove()
    maps, gradients = stored["maps"].detach(), stored["gradient"]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    cam = functional.relu((weights * maps).sum(dim=1, keepdim=True))
    cam = functional.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    peak = cam.max()
    return (cam / peak if peak > 0 else cam).cpu().numpy()


ANATOMY = ["Left Lung", "Right Lung", "Heart"]
"""Structures used from the segmentation model (patient's left and right)."""


def anatomy_masks(images: torch.Tensor, batch_size: int = 16) -> dict[str, np.ndarray]:
    """Segment lungs and heart with the torchxrayvision PSPNet (Cohen et al., 2022; Lian et al., 2021).

    Dense pneumonic opacities are often left out of the predicted lung masks, so each lung is
    filled to its convex hull: the lung field including the opaque parts. Results are cached in
    ``data/cache/`` (gitignored), keyed by the image bytes.

    Args:
        images: Grey ``uint8`` images, shape (n, 1, H, W).
        batch_size: Images per forward pass.

    Returns:
        Boolean masks, shape (n, H, W), keyed ``lungs`` (both lung fields), ``left_lung`` and
        ``right_lung`` (convex hulls) and ``heart`` (as predicted); each = sigmoid output > 0.5,
        resized to the input size.
    """
    key = hashlib.md5(images.numpy().tobytes()).hexdigest()[:16]
    cache = CACHE_DIR / f"anatomy_{key}.npz"
    if cache.exists():
        return dict(np.load(cache))

    import torchxrayvision as xrv

    segmenter = xrv.baseline_models.chestx_det.PSPNet().to(device()).eval()
    channels = [segmenter.targets.index(t) for t in ANATOMY]
    masks = []
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Input size")  # 224 x 224 is resized to 512 x 512
        for batch in images.split(batch_size):
            x = batch.to(device()).float() / 255 * 2048 - 1024  # torchxrayvision scale [-1024, 1024]
            logits = segmenter(x)[:, channels]
            logits = functional.interpolate(
                logits, size=images.shape[-2:], mode="bilinear", align_corners=False
            )
            masks.append((logits > 0).cpu().numpy())
    masks = np.concatenate(masks)
    left, right = (
        np.stack([convex_hull_image(m) if m.any() else m for m in side])
        for side in (masks[:, 0], masks[:, 1])
    )
    result = {"lungs": left | right, "left_lung": left, "right_lung": right, "heart": masks[:, 2]}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **result)
    return result


def heart_position(masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Horizontal position of the heart relative to the midline between the lungs.

    The midline is halfway between the outer edges of the two lung masks. On a standard frontal
    radiograph the patient's left is on the image's right, so a normal heart lies right of the midline.

    Args:
        masks: Output of :func:`anatomy_masks`.

    Returns:
        One row per image: ``heart_offset`` (heart centroid minus midline, as a share of the lung
        field width; positive = image right = patient's left; NaN if the lungs or the heart were not found).
    """
    offsets = []
    for lungs, heart in zip(masks["lungs"], masks["heart"], strict=True):
        lung_columns = np.flatnonzero(lungs.any(axis=0))
        if len(lung_columns) == 0 or not heart.any():
            offsets.append(np.nan)
            continue
        left_edge, right_edge = lung_columns.min(), lung_columns.max()
        midline, width = (left_edge + right_edge) / 2, max(right_edge - left_edge, 1)
        offsets.append((np.nonzero(heart)[1].mean() - midline) / width)
    return pd.DataFrame({"heart_offset": offsets})


def share_inside(heatmap: np.ndarray, mask: np.ndarray) -> float:
    """Share of the positive heatmap mass that lies inside ``mask`` (NaN if there is none)."""
    positive = np.clip(heatmap, 0, None)
    total = positive.sum()
    return float(positive[mask].sum() / total) if total > 0 else float("nan")


SUPERPIXELS = 60
"""Target number of SLIC superpixels per image: regions of about 30 x 30 pixels at 224 x 224."""


def superpixels(image: torch.Tensor, n_segments: int = SUPERPIXELS) -> np.ndarray:
    """SLIC superpixels (Achanta et al., 2012) of one grey ``uint8`` image (1, H, W); labels (H, W) from 0."""
    grey = image[0].numpy().astype(np.float64) / 255
    return slic(grey, n_segments=n_segments, compactness=0.1, channel_axis=None, start_label=0)


def lime_classifier(model: nn.Module, batch_size: int = 64) -> Callable[[np.ndarray], np.ndarray]:
    """Wrap a classifier for LIME: RGB arrays (n, H, W, 3) in [0, 1] → class probabilities (n, 2)."""

    @torch.no_grad()
    def classify(images: np.ndarray) -> np.ndarray:
        """Return softmax probabilities (Normal, Pneumonia) for LIME's perturbed images."""
        grey = torch.from_numpy(images[..., 0]).float().mul(255).unsqueeze(1)
        probabilities = []
        for batch in grey.split(batch_size):
            with torch.autocast(device().type, dtype=torch.bfloat16):
                logits = model(normalise(batch.to(device())))
            probabilities.append(torch.softmax(logits.float(), dim=1).cpu())
        return torch.cat(probabilities).numpy()

    return classify


# lime 0.2.0.1 always shows a tqdm progress bar over the perturbed batches; iterate silently instead
lime_image.tqdm = iter

LIME_SAMPLES = 1000
"""Perturbed images per LIME explanation."""


def lime_weights(
    model: nn.Module,
    image: torch.Tensor,
    segments: np.ndarray,
    target: int = 1,
    num_samples: int = LIME_SAMPLES,
    seed: int = SEED,
) -> tuple[np.ndarray, float]:
    """LIME (Ribeiro et al., 2016) weight of every superpixel for the ``target`` class.

    Switched-off superpixels are filled with the image's mean grey level; a ridge regression,
    weighted by similarity to the original image, is fitted to the class probability.

    Args:
        model: Trained classifier in evaluation mode.
        image: One grey ``uint8`` image, shape (1, H, W).
        segments: Superpixel labels from :func:`superpixels`.
        target: Class to explain (1 = Pneumonia).
        num_samples: Perturbed images.
        seed: Seed for the perturbations.

    Returns:
        Weight per superpixel (positive = supports ``target``), and the local model's R^2 (``score``).
    """
    rgb = np.repeat(image[0].numpy()[..., None], 3, axis=2).astype(np.float64) / 255
    explainer = lime_image.LimeImageExplainer(random_state=seed)
    explanation = explainer.explain_instance(
        rgb,
        lime_classifier(model),
        labels=(target,),
        hide_color=float(rgb.mean()),
        num_features=int(segments.max()) + 1,
        num_samples=num_samples,
        batch_size=100,
        segmentation_fn=lambda _image: segments,
        random_seed=seed,
    )
    weights = np.zeros(int(segments.max()) + 1)
    for feature, weight in explanation.local_exp[target]:
        weights[feature] = weight
    return weights, float(explanation.score)


def weights_to_map(weights: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Paint each superpixel with its weight, shape (H, W)."""
    return weights[segments]


def per_superpixel(heatmap: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Mean heatmap value inside each superpixel, so pixel maps can be compared with LIME weights."""
    sums = np.bincount(segments.ravel(), weights=heatmap.ravel())
    return sums / np.bincount(segments.ravel())


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int = 5) -> float:
    """Share of the ``k`` highest-scoring superpixels of ``a`` that are also among the top ``k`` of ``b``."""
    return len(set(np.argsort(a)[-k:]) & set(np.argsort(b)[-k:])) / k


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation between two per-superpixel scores."""
    return float(spearmanr(a, b).statistic)


@torch.no_grad()
def deletion_drop(
    model: nn.Module,
    image: torch.Tensor,
    segments: np.ndarray,
    scores: np.ndarray,
    k: int = 5,
    seed: int = SEED,
) -> tuple[float, float]:
    """Drop in P(Pneumonia) when the ``k`` top-scoring superpixels are greyed out, vs ``k`` drawn at random.

    Args:
        model: Trained classifier.
        image: One grey ``uint8`` image, shape (1, H, W).
        segments: Superpixel labels.
        scores: Score per superpixel (LIME weights or Grad-CAM means).
        k: Superpixels removed.
        seed: Seed for the comparison draw.

    Returns:
        (drop for the top ``k``, drop for ``k`` drawn superpixels), each = original P - masked P.
    """
    fill = image.float().mean()
    rng = np.random.default_rng(seed)

    def probability(removed: np.ndarray) -> float:
        """P(Pneumonia) with the ``removed`` superpixels set to the image's mean grey level."""
        masked = image.float().clone()
        masked[0][torch.from_numpy(np.isin(segments, removed))] = fill
        with torch.autocast(device().type, dtype=torch.bfloat16):
            logits = model(normalise(masked.round().to(torch.uint8).unsqueeze(0).to(device())))
        return float(torch.softmax(logits.float(), dim=1)[0, 1])

    original = probability(np.array([], dtype=int))
    top = np.argsort(scores)[-k:]
    drawn = rng.choice(len(scores), size=k, replace=False)
    return original - probability(top), original - probability(drawn)


def timed(function: Callable[[], object]) -> tuple[object, float]:
    """Run ``function`` and return its result with the wall-clock seconds it took (GPU synchronised)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    result = function()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, time.perf_counter() - start


OUTCOMES = ["TN", "TP", "FP", "FN"]
"""Confusion-matrix cells with Pneumonia as the positive class."""


def outcomes(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Label each image TN / TP / FP / FN (Pneumonia = positive)."""
    labels = np.array([["TN", "FP"], ["FN", "TP"]])
    return labels[np.asarray(targets), np.asarray(predictions)]


def select_cases(targets: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, int]:
    """Pick one typical image per confusion-matrix cell: the (lower) median P(Pneumonia) within the cell.

    Args:
        targets: True classes.
        probabilities: P(Pneumonia) per image.
        threshold: Decision threshold of the model.

    Returns:
        Row position per outcome in :data:`OUTCOMES` order; empty cells are left out.
    """
    cells = outcomes(targets, (probabilities >= threshold).astype(int))
    cases = {}
    for outcome in OUTCOMES:
        members = np.flatnonzero(cells == outcome)
        if len(members):
            ordered = members[np.argsort(probabilities[members], kind="stable")]
            cases[outcome] = int(ordered[(len(ordered) - 1) // 2])
    return cases
