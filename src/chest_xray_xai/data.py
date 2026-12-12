"""Download, index, audit, split and load the chest X-ray images."""

import hashlib
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset
from torchvision.transforms import v2

from brain_mri_xai.data import find_similar_pairs, group_images
from chest_xray_xai import SEED

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
CXR_DIR = DATA_DIR / "chest_xray"
CACHE_DIR = DATA_DIR / "cache"

DATASET_HANDLE = "paultimothymooney/chest-xray-pneumonia/versions/2"
"""Kaggle dataset (Kermany et al., 2018) at a pinned version, so the files cannot change."""

SPLITS = ["train", "val", "test"]
CLASSES = ["NORMAL", "PNEUMONIA"]
"""Folder names; list position = target (NORMAL = 0, PNEUMONIA = 1, the positive class)."""

CLASS_LABELS = {"NORMAL": "Normal", "PNEUMONIA": "Pneumonia"}
"""Display labels for figures and tables."""

EXPECTED_COUNTS = {
    ("train", "NORMAL"): 1341,
    ("train", "PNEUMONIA"): 3875,
    ("val", "NORMAL"): 8,
    ("val", "PNEUMONIA"): 8,
    ("test", "NORMAL"): 234,
    ("test", "PNEUMONIA"): 390,
}
"""Images per published split and class in version 2 (5,856 in total)."""

IMAGE_SIZE = 224
"""Input height and width of the ImageNet-pretrained networks."""

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

NEAR_IDENTICAL_CORRELATION = 0.97
"""Pixel correlation (256 x 256) from which two images count as near-identical (same radiograph)."""


def download_dataset(root: Path = CXR_DIR) -> Path:
    """Download the pinned Kaggle version into ``root``, unless it is already there.

    The archive holds the images twice (``chest_xray/`` and ``chest_xray/chest_xray/``) plus
    macOS metadata files; only the top-level ``train``, ``val`` and ``test`` folders are kept.

    Args:
        root: Destination; gets ``train/``, ``val/`` and ``test/``, each with ``NORMAL/`` and ``PNEUMONIA/``.

    Returns:
        ``root``.
    """
    if not root.exists():
        import kagglehub

        staging = root.with_name(root.name + "_download")
        kagglehub.dataset_download(DATASET_HANDLE, output_dir=str(staging))
        root.mkdir(parents=True)
        for split in SPLITS:
            shutil.move(staging / "chest_xray" / split, root / split)
        shutil.rmtree(staging)
        for junk in root.rglob(".DS_Store"):
            junk.unlink()
    return root


def _patient(file: str) -> tuple[str, str]:
    """Patient identifier and image kind (normal / bacteria / virus) from a file name."""
    if match := re.match(r"person(\d+)_(bacteria|virus)_", file):
        return f"person{match[1]}", match[2]
    match = re.match(r"(NORMAL2-)?IM-(\d+)-", file)
    return f"{match[1] or ''}IM-{match[2]}", "normal"


def index_images(root: Path = CXR_DIR) -> pd.DataFrame:
    """List every image with its split, class, patient, size, colour mode and content hash.

    Args:
        root: Folder from :func:`download_dataset`.

    Returns:
        One row per file: ``path``, ``file``, ``split``, ``label``, ``target``, ``patient`` (from the
        file name), ``kind`` (normal / bacteria / virus), ``width``, ``height``, ``mode`` and ``md5``.
    """
    rows = []
    for split in SPLITS:
        for target, label in enumerate(CLASSES):
            for path in sorted((root / split / label).glob("*.jpeg")):
                with Image.open(path) as image:
                    width, height, mode = *image.size, image.mode
                md5 = hashlib.md5(path.read_bytes()).hexdigest()
                rows.append(
                    (path, path.name, split, label, target, *_patient(path.name), width, height, mode, md5)
                )
    columns = [
        "path",
        "file",
        "split",
        "label",
        "target",
        "patient",
        "kind",
        "width",
        "height",
        "mode",
        "md5",
    ]
    return pd.DataFrame(rows, columns=columns)


def similar_pairs(index: pd.DataFrame) -> pd.DataFrame:
    """Candidate copies: image pairs with a pixel correlation of at least 0.95 at 128 x 128.

    Uses ``brain_mri_xai.data.find_similar_pairs`` (difference-hash shortlist, then pixel
    correlation, mirrored images included). Chest radiographs of different patients routinely
    correlate at 0.85-0.90, so only much higher correlations point to the same radiograph.
    The result is cached in ``data/cache/`` (gitignored).

    Returns:
        One row per pair: ``a`` < ``b`` (row positions in ``index``), ``mirrored`` and
        ``correlation`` (256 x 256).
    """
    key = hashlib.md5("|".join(map(str, index["path"])).encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"pairs_{key}.csv"
    if cache.exists():
        return pd.read_csv(cache)
    pairs = find_similar_pairs(index, min_coarse_correlation=0.95)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(cache, index=False)
    return pairs


def flag_duplicates(index: pd.DataFrame, pairs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Group near-identical images and mark test images with a copy or a patient in the training data.

    Args:
        index: Output of :func:`index_images`.
        pairs: Output of :func:`similar_pairs`; computed if not given.

    Returns:
        ``index`` (fresh row index) with ``copy_group`` (near-identical images, exact copies included),
        ``group`` (images linked by patient or by copy, used to keep them on one side of a split) and
        boolean ``test_copy`` (test image with a near-identical image in train/val) and
        ``test_patient`` (test image whose file-name patient also appears in train/val).
    """
    index = index.reset_index(drop=True)
    if pairs is None:
        pairs = similar_pairs(index)
    first_file = index.reset_index().groupby("md5")["index"].transform("first")
    repeated = first_file != index.index
    exact = pd.DataFrame({"a": first_file[repeated], "b": index.index[repeated], "correlation": 1.0})
    copies = pd.concat([pairs, exact], ignore_index=True)
    index["copy_group"] = group_images(len(index), copies, NEAR_IDENTICAL_CORRELATION)

    patient_codes = index["patient"].astype("category").cat.codes.to_numpy()
    first_of_patient = pd.Series(index.index).groupby(patient_codes).transform("first")
    same_patient = pd.DataFrame({"a": first_of_patient, "b": index.index, "correlation": 1.0})
    near_identical = copies[copies["correlation"] >= NEAR_IDENTICAL_CORRELATION].assign(correlation=1.0)
    index["group"] = group_images(
        len(index), pd.concat([near_identical, same_patient], ignore_index=True), 1.0
    )

    is_test = index["split"] == "test"
    index["test_copy"] = is_test & index["copy_group"].isin(index.loc[~is_test, "copy_group"])
    index["test_patient"] = is_test & index["patient"].isin(index.loc[~is_test, "patient"])
    return index


def split_train_validation(
    index: pd.DataFrame, validation_size: float = 0.15, seed: int = SEED
) -> pd.DataFrame:
    """Merge the published train and val folders and re-split them into train / validation.

    Linked images (same ``group``: one patient or near-identical copies) stay on one side; classes
    are stratified as far as the groups allow. The published test folder is kept as it is.

    Args:
        index: Output of :func:`flag_duplicates`.
        validation_size: Approximate share of the train + val images held out for model selection.
        seed: Seed for the grouped, stratified split.

    Returns:
        ``index`` with a ``subset`` column: train / validation / test.
    """
    index = index.copy()
    pool = index[index["split"] != "test"]
    folds = StratifiedGroupKFold(n_splits=round(1 / validation_size), shuffle=True, random_state=seed)
    _, validation = next(folds.split(pool, pool["target"], groups=pool["group"]))
    index["subset"] = np.where(index["split"] == "test", "test", "train")
    index.loc[pool.index[validation], "subset"] = "validation"
    return index


def load_images(paths: pd.Series, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Read images in grey scale (RGB files converted) and resize them to ``size`` x ``size``.

    Decoded arrays are cached in ``data/cache/`` (gitignored), keyed by the file list and size.

    Returns:
        ``uint8`` tensor, shape (n, 1, size, size).
    """
    key = hashlib.md5(("|".join(map(str, paths)) + f"|{size}").encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"grey_{size}_{key}.npy"
    if cache.exists():
        array = np.load(cache)
    else:
        array = np.stack(
            [
                np.asarray(Image.open(path).convert("L").resize((size, size), Image.Resampling.BILINEAR))
                for path in paths
            ]
        )
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.save(cache, array)
    return torch.from_numpy(array).unsqueeze(1)


def normalise(images: torch.Tensor) -> torch.Tensor:
    """Repeat grey ``uint8`` images to three channels, scale to [0, 1] and apply the ImageNet statistics.

    Args:
        images: ``uint8`` tensor, shape (1, H, W) or (n, 1, H, W).

    Returns:
        ``float32`` tensor with three channels.
    """
    scaled = images.float().div(255).expand(*images.shape[:-3], 3, *images.shape[-2:])
    return (scaled - IMAGENET_MEAN.to(images.device)) / IMAGENET_STD.to(images.device)


def denormalise(images: torch.Tensor) -> torch.Tensor:
    """Undo :func:`normalise`, returning the grey image(s) in [0, 1] for display, shape (..., H, W)."""
    return (images.cpu() * IMAGENET_STD + IMAGENET_MEAN).clamp(0, 1).mean(dim=-3)


AUGMENTATION = v2.Compose(
    [
        v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        v2.ColorJitter(brightness=0.1, contrast=0.1),
    ]
)
"""Training-only augmentation: small rotation, shift, zoom and brightness / contrast change.
No horizontal flip (a flip moves the heart to the right side, see notebook 08)."""


class ChestXrayDataset(Dataset):
    """Pre-loaded grey images with optional augmentation.

    Args:
        images: ``uint8`` tensor from :func:`load_images`.
        targets: 0 = Normal, 1 = Pneumonia.
        augment: Apply :data:`AUGMENTATION` (training only).
    """

    def __init__(self, images: torch.Tensor, targets: np.ndarray, augment: bool = False) -> None:
        self.images = images
        self.targets = torch.as_tensor(np.asarray(targets), dtype=torch.long)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the normalised image (3, H, W) and its target."""
        image = self.images[i]
        if self.augment:
            image = AUGMENTATION(image)
        return normalise(image), self.targets[i]
