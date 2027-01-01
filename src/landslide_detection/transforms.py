"""Random changes that give the model more variety during training.

Every image is a [4, height, width] tensor: red, green, blue and DEM.

- Position changes (flip, turn, shift) move all four channels together, so
  each pixel keeps the terrain value that belongs to it.
- Color changes touch only red, green and blue. The DEM is not a color.

Use these on training images only. Validation and test images stay unchanged.
Resize images to a square first, because a quarter turn swaps height and width.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

RGB = slice(0, 3)
MAX_RGB_VALUE = 255.0


@dataclass(frozen=True)
class Geometry:
    """One choice of position changes, applied to all four channels."""

    flip: bool = False  # Mirror left to right.
    quarter_turns: int = 0  # Number of 90-degree turns, counterclockwise.
    shift_down: int = 0  # Pixels; a negative number shifts up.
    shift_right: int = 0  # Pixels; a negative number shifts left.


def apply_geometry(image: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    """Flip, then turn, then shift the image and its DEM together."""
    if geometry.flip:
        image = image.flip(2)
    image = image.rot90(geometry.quarter_turns, dims=(1, 2))
    return _shift(image, geometry.shift_down, geometry.shift_right)


def adjust_color(image: torch.Tensor, brightness: float, contrast: float) -> torch.Tensor:
    """Change brightness and contrast of RGB only. A value of 1.0 changes nothing."""
    result = image.clone()
    rgb = image[RGB]
    average = rgb.mean()
    rgb = (rgb - average) * contrast + average
    result[RGB] = (rgb * brightness).clamp(0, MAX_RGB_VALUE)
    return result


class TrainingAugmentation:
    """Apply a new random change each time a training image is loaded.

    Without a generator, this uses PyTorch's main random numbers, which
    DataLoader sets differently for each of its worker processes.
    """

    def __init__(
        self,
        max_shift: float = 0.1,
        color_strength: float = 0.1,
        generator: torch.Generator | None = None,
    ):
        self.max_shift = max_shift  # Largest shift, as a share of the image size.
        self.color_strength = color_strength  # 0.1 means between 90% and 110%.
        self.generator = generator

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        _, height, width = image.shape
        # One draw is used for all channels, so RGB and DEM cannot drift apart.
        geometry = Geometry(
            flip=bool(self._random_int(0, 1)),
            quarter_turns=self._random_int(0, 3),
            shift_down=self._random_shift(height),
            shift_right=self._random_shift(width),
        )
        image = apply_geometry(image, geometry)
        if self.color_strength == 0:
            return image  # Terrain maps have no colors, and may hold values below 0.
        return adjust_color(image, self._random_factor(), self._random_factor())

    def _random_int(self, low: int, high: int) -> int:
        """Pick a whole number from low to high, including both ends."""
        return int(torch.randint(low, high + 1, (), generator=self.generator))

    def _random_shift(self, size: int) -> int:
        limit = int(size * self.max_shift)
        return self._random_int(-limit, limit)

    def _random_factor(self) -> float:
        random = float(torch.rand((), generator=self.generator))
        return 1 + self.color_strength * (2 * random - 1)


def _shift(image: torch.Tensor, down: int, right: int) -> torch.Tensor:
    """Move the image, filling the gap with a mirrored copy of its edge.

    Filling with zeros would create a false cliff in the DEM.
    """
    if down == 0 and right == 0:
        return image
    _, height, width = image.shape
    pad = max(abs(down), abs(right))
    padded = F.pad(image, (pad, pad, pad, pad), mode="reflect")
    top, left = pad - down, pad - right
    return padded[:, top : top + height, left : left + width]
