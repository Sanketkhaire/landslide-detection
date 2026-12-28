"""Bring red, green, blue and DEM to a similar scale before the CNN sees them.

Each channel has one average and one spread (standard deviation). Measure them
on training photos only, then use the same numbers for every photo. Measuring
validation or test photos would leak information about them into training.

Color changes expect values from 0 to 255, so normalize after augmentation.
"""

from collections.abc import Iterable
from dataclasses import dataclass

import torch

# On a 0 to 255 scale, a smaller spread means the channel is really constant.
MIN_SPREAD = 0.001


@dataclass(frozen=True)
class Normalization:
    """The average and spread of each channel."""

    averages: tuple[float, ...]
    spreads: tuple[float, ...]

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """Normalize one [channels, height, width] image or a batch of them."""
        channels = images.shape[-3]
        if channels != len(self.averages):
            raise ValueError(f"Expected {len(self.averages)} channels, got {channels}")
        # Shape [channels, 1, 1] applies one number to a whole channel.
        averages = images.new_tensor(self.averages).view(-1, 1, 1)
        spreads = images.new_tensor(self.spreads).view(-1, 1, 1)
        return (images - averages) / spreads


def measure_normalization(images: Iterable[torch.Tensor]) -> Normalization:
    """Measure each channel over all pixels of all [channels, height, width] images.

    Images are read one at a time, so they never have to fit in memory together.
    """
    count = 0
    total = total_of_squares = 0.0
    for image in images:
        pixels = image.double().flatten(1)  # float64 keeps the large sums exact enough.
        count += pixels.shape[1]
        total = total + pixels.sum(dim=1)
        total_of_squares = total_of_squares + (pixels**2).sum(dim=1)
    if count == 0:
        raise ValueError("Need at least one image to measure")

    averages = total / count
    # Spread = square root of (average of the squares - square of the average).
    spreads = (total_of_squares / count - averages**2).clamp(min=0).sqrt()
    if (spreads < MIN_SPREAD).any():
        raise ValueError(f"A channel has the same value everywhere: spreads {spreads.tolist()}")
    return Normalization(tuple(averages.tolist()), tuple(spreads.tolist()))
