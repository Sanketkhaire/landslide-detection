"""Cut a large picture of one place into small windows with labels.

The GVLM dataset has two large pictures of each place, one before and one after
the landslides, and an outline of the new landslides. We cut both pictures at the
same positions, so every window shows the same ground twice.

All windows of a run have one size. So the size cannot be a clue about the label.

    landslide   at least 5% of the window is inside an outline
    none        no outline in the window, and none within 30 m of it
    between     everything else: too little landslide to be sure
    empty       a part of the window has no picture, before or after
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from landslide_detection.dataset import IMAGE_SIZE, ImageLoadError, read_rgb, resize

METERS_PER_PIXEL = 0.59
# About 200 m. The middle Bijie photo shows 178 m or 223 m of ground, because our
# sources give 0.8 m and 1.0 m for one Bijie pixel.
WINDOW = 340
LANDSLIDE_SHARE = 0.05
SAFE_DISTANCE = round(30 / METERS_PER_PIXEL)  # 30 m in pixels.
EMPTY_BLOCK = 16  # A block of this size with only one color holds no picture.


@dataclass(frozen=True)
class Place:
    """The two pictures of one place, [height, width, 3], and the outline."""

    name: str
    before: np.ndarray
    after: np.ndarray
    outline: np.ndarray  # True inside a new landslide.


@dataclass(frozen=True)
class Window:
    """The position of one window, and what the outline says about it."""

    top: int
    left: int
    side: int
    share: float  # How much of the window is inside an outline.
    kind: str

    def cut(self, picture: np.ndarray) -> np.ndarray:
        return picture[self.top : self.top + self.side, self.left : self.left + self.side]


def load_place(folder: Path) -> Place:
    """Read one GVLM folder and check that its three files fit together."""
    before, after = read_rgb(folder / "im1.png"), read_rgb(folder / "im2.png")
    outline = cv2.imread(str(folder / "ref.png"), cv2.IMREAD_UNCHANGED)
    if outline is None or outline.ndim != 2 or not np.isin(outline, (0, 255)).all():
        raise ImageLoadError(f"{folder}: the outline must have only the values 0 and 255")
    if before.shape != after.shape or outline.shape != before.shape[:2]:
        raise ImageLoadError(f"{folder}: the three files have different sizes")
    return Place(folder.name, before, after, outline == 255)


def grid_windows(place: Place, side: int = WINDOW) -> list[Window]:
    """Cover the place with windows side by side. A narrower rest at the border is left out."""
    height, width = place.outline.shape
    positions = [
        (top, left)
        for top in range(0, height - side + 1, side)
        for left in range(0, width - side + 1, side)
    ]
    return _label(place, positions, side)


def centered_windows(place: Place, side: int = WINDOW) -> list[Window]:
    """Put a window on the middle of each landslide, the largest landslide first.

    A landslide close to an earlier window gets none, so no ground counts often.
    """
    height, width = place.outline.shape
    if min(height, width) < side:
        return []
    count, _, numbers, centers = cv2.connectedComponentsWithStats(
        place.outline.astype(np.uint8), connectivity=8
    )
    by_size = sorted(range(1, count), key=lambda i: -numbers[i, cv2.CC_STAT_AREA])
    positions = []
    for i in by_size:  # Number 0 is the ground outside.
        x, y = centers[i]
        top = min(max(round(y - side / 2), 0), height - side)  # Stay inside the picture.
        left = min(max(round(x - side / 2), 0), width - side)
        if all(max(abs(top - a), abs(left - b)) >= side for a, b in positions):
            positions.append((top, left))
    return [window for window in _label(place, positions, side) if window.kind == "landslide"]


def count_kinds(windows: Sequence[Window]) -> dict[str, int]:
    counts = Counter(window.kind for window in windows)
    return {kind: counts[kind] for kind in ("landslide", "none", "between", "empty")}


def window_images(picture: np.ndarray, windows: Sequence[Window]) -> torch.Tensor:
    """Return the windows as a model input, resized in the same way as the Bijie photos."""
    return torch.stack([resize(window.cut(picture), IMAGE_SIZE) for window in windows])


def _label(place: Place, positions: Sequence[tuple[int, int]], side: int) -> list[Window]:
    # The distance of each pixel to the nearest outline.
    distance = cv2.distanceTransform(
        (~place.outline).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    empty = _empty_ground(place.before) | _empty_ground(place.after)
    windows = []
    for top, left in positions:
        area = np.s_[top : top + side, left : left + side]
        share = float(place.outline[area].mean())
        if empty[area].any():
            kind = "empty"
        elif share >= LANDSLIDE_SHARE:
            kind = "landslide"
        elif distance[area].min() > SAFE_DISTANCE:
            kind = "none"
        else:
            kind = "between"
        windows.append(Window(top, left, side, share, kind))
    return windows


def _empty_ground(picture: np.ndarray) -> np.ndarray:
    """Mark the blocks in which all pixels have one color."""
    height, width = (size // EMPTY_BLOCK for size in picture.shape[:2])
    blocks = picture[: height * EMPTY_BLOCK, : width * EMPTY_BLOCK].reshape(
        height, EMPTY_BLOCK, width, EMPTY_BLOCK, 3
    )
    one_color = (blocks.max(axis=(1, 3)) == blocks.min(axis=(1, 3))).all(axis=-1)
    empty = np.zeros(picture.shape[:2], dtype=bool)
    empty[: height * EMPTY_BLOCK, : width * EMPTY_BLOCK] = one_color.repeat(
        EMPTY_BLOCK, axis=0
    ).repeat(EMPTY_BLOCK, axis=1)
    return empty
