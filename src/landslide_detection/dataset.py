"""Load satellite images and DEMs as tensors a CNN can use.

Each example becomes a tensor of shape [4, size, size]. The channels are red,
green, blue and DEM, in that order. The photo and DEM have different sizes on
disk, so both are resized first. Photo values stay on their 0 to 255 scale.

DEMs get two extra steps, so that they reveal less about their original size: they
are shrunk to one small size first, and stretched to 0 to 255 at the end. A model
may still find weaker clues.

The DEM channel can hold the height or the steepness of the ground.
"""

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from landslide_detection.pairing import ImagePair

IMAGE_SIZE = 256
# Landslide DEMs are usually smaller, so enlarging them straight to 256 leaves
# them blurrier, and a CNN could use that blur to guess the label.
DEM_SIZE = 48
# DEM files store whole numbers, which leaves small false steps. Steepness shows
# them, and they reveal the size of the file. Shrinking this far averages them away.
SMOOTH_DEM_SIZE = 16
TERRAIN_FORMS = ("height", "steepness", "smooth_steepness")  # For the DEM channel.
# The largest difference between a real photo and its DEM is about 2%.
MAX_SHAPE_DIFFERENCE = 0.05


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


def resize(image: np.ndarray, size: int) -> torch.Tensor:
    """Resize [height, width] or [height, width, channels] to [channels, size, size].

    New pixels are blended from nearby old ones. When an image shrinks,
    antialias also blends in the pixels that would otherwise be skipped.
    """
    if image.ndim == 2:
        image = image[:, :, np.newaxis]
    # Training needs decimal numbers. float32 holds every 8-bit and 16-bit
    # whole number exactly. PyTorch expects channels first.
    tensor = torch.from_numpy(image.astype(np.float32)).permute(2, 0, 1)
    batch = tensor.unsqueeze(0)  # interpolate expects a batch of images.
    resized = F.interpolate(
        batch, size=(size, size), mode="bilinear", align_corners=False, antialias=True
    )
    return resized.squeeze(0)


def stretch(dem: torch.Tensor) -> torch.Tensor:
    """Make the lowest value 0 and the highest 255, keeping the order and proportions."""
    low, high = dem.min(), dem.max()
    return (dem - low) / (high - low) * 255


def steepness(dem: torch.Tensor) -> torch.Tensor:
    """Return how much the height changes per pixel, in the steepest direction.

    Our DEMs hold no real heights, so this is not an angle in degrees.
    """
    down, right = torch.gradient(dem, dim=(-2, -1))
    return torch.hypot(down, right)  # Square root of down² + right².


def load_pair(
    pair: ImagePair, size: int = IMAGE_SIZE, terrain: str = "height"
) -> torch.Tensor:
    """Resize a photo and its DEM and stack them into a [4, size, size] tensor.

    The DEM is also shrunk to DEM_SIZE first. Heights are stretched to 0 to 255 at
    the end. Steepness is measured on the small, stretched DEM and then enlarged.
    Smooth steepness is the same, but shrinks the DEM to SMOOTH_DEM_SIZE.
    A blank DEM becomes all zeros.
    """
    if terrain not in TERRAIN_FORMS:
        raise ValueError(f"Unknown terrain '{terrain}'. Choose from {TERRAIN_FORMS}.")
    rgb = read_rgb(pair.rgb_path)
    dem = read_dem(pair.dem_path)
    # The sizes may differ, but both must cover the same area of ground, so
    # their width-to-height ratios should be nearly equal.
    rgb_ratio = rgb.shape[1] / rgb.shape[0]
    dem_ratio = dem.shape[1] / dem.shape[0]
    if abs(rgb_ratio / dem_ratio - 1) > MAX_SHAPE_DIFFERENCE:
        raise ImageLoadError(
            f"{pair.sample_id}: satellite image is {rgb.shape[:2]} but DEM is "
            f"{dem.shape} (height, width), so they may not show the same area"
        )
    if dem.min() == dem.max():
        # Stretching a blank DEM would divide by zero or enlarge rounding errors.
        dem_channel = torch.zeros(1, size, size)
    elif terrain != "height":
        # Measuring after the enlarging would add blocks and a false flat frame.
        small_size = DEM_SIZE if terrain == "steepness" else SMOOTH_DEM_SIZE
        small_dem = stretch(resize(dem, small_size))
        dem_channel = resize(steepness(small_dem)[0].numpy(), size)
    else:
        # Shrinking pulls the extreme values inward, and more so in large DEMs, so
        # the stretch must come after it.
        small_dem = resize(dem, DEM_SIZE)[0].numpy()
        dem_channel = stretch(resize(small_dem, size))
    return torch.cat([resize(rgb, size), dem_channel])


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
        image_size: int = IMAGE_SIZE,
        terrain: str = "height",
    ):
        if len(pairs) != len(labels):
            raise ValueError(f"Got {len(pairs)} pairs but {len(labels)} labels")
        if any(label not in (0, 1) for label in labels):
            raise ValueError("Labels must be 0 (no landslide) or 1 (landslide)")
        self.pairs = list(pairs)
        self.labels = list(labels)
        self.transform = transform
        self.image_size = image_size
        self.terrain = terrain

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = load_pair(self.pairs[index], self.image_size, self.terrain)
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[index], dtype=torch.float32)
        return image, label


class StoredPhotos(Dataset):
    """Load every example once and keep it in memory, so each epoch starts fast.

    The transform runs each time an example is used, so random changes differ
    from epoch to epoch. The stored images themselves stay unchanged.
    """

    def __init__(
        self,
        dataset: Dataset,
        transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ):
        with ThreadPoolExecutor() as pool:  # map keeps the original order.
            examples = list(pool.map(dataset.__getitem__, range(len(dataset))))
        self.images = [image for image, _ in examples]
        self.labels = [label for _, label in examples]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index]


def _read_unchanged(path: Path) -> np.ndarray:
    """Read an image without letting OpenCV change its type or channels."""
    if not Path(path).is_file():
        raise ImageLoadError(f"{path}: file not found")
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ImageLoadError(f"{path}: not a readable image")
    return image
