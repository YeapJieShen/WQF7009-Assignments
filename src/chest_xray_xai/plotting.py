"""Image and explanation panels for the chest X-ray notebooks (theme: ``stroke_shap.plotting``)."""

import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.image import AxesImage
from skimage.segmentation import find_boundaries

CLASS_COLORS = {"NORMAL": "#2a78d6", "PNEUMONIA": "#eb6834"}
"""Blue = Normal, orange = Pneumonia (shared palette)."""

MODEL_COLORS = {"vgg16": "#2a78d6", "densenet121": "#eb6834", "efficientnet_b0": "#1baf7a"}


def show_image(ax: Axes, image: torch.Tensor) -> AxesImage:
    """Draw one grey ``uint8`` image (1, H, W) without axes."""
    ax.set_axis_off()
    return ax.imshow(image[0].numpy(), cmap="gray", vmin=0, vmax=255)


def show_outline(ax: Axes, mask: np.ndarray, color: str = "#1baf7a") -> None:
    """Draw the outline of a boolean mask (e.g. the lungs)."""
    ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=0.6)


def show_grad_cam(ax: Axes, image: torch.Tensor, cam: np.ndarray, alpha: float = 0.45) -> AxesImage:
    """Draw a Grad-CAM heatmap over the grey image (yellow = strongest evidence for the explained class)."""
    show_image(ax, image)
    return ax.imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=alpha)


def show_lime(ax: Axes, image: torch.Tensor, weight_map: np.ndarray, segments: np.ndarray) -> AxesImage:
    """Draw LIME superpixel weights over the grey image: red = supports the class, blue = against.

    The colour scale is symmetric around zero, scaled to the largest absolute weight of the image;
    superpixel borders are drawn in white.
    """
    show_image(ax, image)
    limit = np.abs(weight_map).max() or 1.0
    shown = ax.imshow(weight_map, cmap="bwr", vmin=-limit, vmax=limit, alpha=0.5)
    borders = np.ma.masked_where(~find_boundaries(segments, mode="inner"), np.ones_like(segments))
    ax.imshow(borders, cmap="gray", vmin=0, vmax=1, alpha=0.6, interpolation="nearest")
    return shown
