"""Load satellite images and DEMs as tensors a CNN can use.

Each example becomes a tensor of shape [4, height, width]. The channels are
red, green, blue and DEM, in that order. Values stay exactly as they were
saved; rescaling comes later, once we know what the real data looks like.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from landslide_detection.pairing import ImagePair


class ImageLoadError(ValueError):
    """Raised when an image cannot be read or is not what we expect."""


def read_rgb(path: Path) -> np.ndarray:
    """Read a satellite image as [height, width, 3] in red, green, blue order."""
    image = _read_unchanged(path)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ImageLoadError(
            f"{path}: expected 3 color channels of 8-bit values, "
            f"found shape {image.shape} and type {image.dtype}"
        )
    # OpenCV loads colors as blue, green, red.
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_dem(path: Path) -> np.ndarray:
    """Read a DEM as [height, width], keeping its original values."""
    dem = _read_unchanged(path)
    if dem.ndim != 2:
        raise ImageLoadError(f"{path}: expected 1 DEM channel, found shape {dem.shape}")
    if not np.isfinite(dem).all():
        raise ImageLoadError(f"{path}: DEM contains NaN or infinite values")
    return dem


def load_pair(pair: ImagePair) -> torch.Tensor:
    """Stack one satellite image and its DEM into a [4, height, width] tensor."""
    rgb = read_rgb(pair.rgb_path)
    dem = read_dem(pair.dem_path)
    if rgb.shape[:2] != dem.shape:
        raise ImageLoadError(
            f"{pair.sample_id}: satellite image is {rgb.shape[:2]} "
            f"but DEM is {dem.shape} (height, width)"
        )
    # Decimal numbers are needed for training. float32 holds every 8-bit and
    # 16-bit whole number exactly, so no height detail is lost.
    stacked = np.dstack([rgb.astype(np.float32), dem.astype(np.float32)])
    # OpenCV puts channels last; PyTorch expects them first.
    return torch.from_numpy(stacked).permute(2, 0, 1).contiguous()


class LandslideDataset(Dataset):
    """Give PyTorch one (image tensor, label) example at a time.

    Labels are 1 for landslide and 0 for no landslide. They are returned
    separately and never placed inside the image tensor.

    Pass a transform for training images only, so that validation and test
    images are the same every time.
    """

    def __init__(
        self,
        pairs: Sequence[ImagePair],
        labels: Sequence[int],
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        if len(pairs) != len(labels):
            raise ValueError(f"Got {len(pairs)} pairs but {len(labels)} labels")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("Labels must be 0 (no landslide) or 1 (landslide)")
        self.pairs = list(pairs)
        self.labels = list(labels)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = load_pair(self.pairs[index])
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return image, label


def _read_unchanged(path: Path) -> np.ndarray:
    """Read an image without letting OpenCV change its type or channels."""
    if not Path(path).is_file():
        raise ImageLoadError(f"{path}: file not found")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageLoadError(f"{path}: not a readable image")
    return image
