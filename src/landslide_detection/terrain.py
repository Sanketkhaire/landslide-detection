"""Turn a raw DEM into five terrain maps, without showing how large the file was.

The DEMs hold no real heights: each file is stretched to 0 to 255. So the maps
only describe the shape of the ground inside one photo:

    height      low and high places
    slope       how fast the height changes
    curvature   above 0 in hollows, below 0 on bumps
    tpi_small   height compared with the ground close by
    tpi_large   height compared with a wider area

TPI means Topographic Position Index. All files get the same blur, because a
sharper map would reveal a larger file, and file size is a clue about the class.
"""

import cv2
import numpy as np
import torch

from landslide_detection.dataset import resize

MAP_NAMES = ("height", "slope", "curvature", "tpi_small", "tpi_large")
MAP_SIZE = 128
# Every map is made a little larger, and this many pixels are cut off each side.
# The blur knows less about the ground at the border.
BORDER = 10
BLUR = 4.5  # Radius (sigma) in map pixels. Phase 1 showed that it hides the file size.
EXTRA_GROUND = 0.4  # Continue the ground this far past each side before the blur.


def square_crop(image: np.ndarray) -> np.ndarray:
    """Keep the largest square in the center. Stretching would change the slopes."""
    side = min(image.shape[:2])
    top, left = (image.shape[0] - side) // 2, (image.shape[1] - side) // 2
    return image[top : top + side, left : left + side]


def photo_window(rgb: np.ndarray, size: int) -> torch.Tensor:
    """Cut a photo to the same ground as the terrain maps and resize it."""
    square = square_crop(rgb)
    cut = round(len(square) * BORDER / (MAP_SIZE + 2 * BORDER))
    return resize(square[cut : len(square) - cut, cut : len(square) - cut], size)


def terrain_maps(dem: np.ndarray, blur: float = BLUR) -> torch.Tensor:
    """Return the maps in the order of MAP_NAMES, as [5, MAP_SIZE, MAP_SIZE].

    A blur of 0 keeps all details. Use it only to measure what the blur removes.
    """
    ground = square_crop(dem).astype(np.float32)
    if ground.min() == ground.max():
        raise ValueError("A blank DEM has no terrain")

    # Continue the slope past the border. A normal mirror would bend it there and
    # draw a false frame in the curvature map.
    side = len(ground)
    extra = round(side * EXTRA_GROUND)
    ground = np.pad(ground, extra, mode="reflect", reflect_type="odd")
    window = MAP_SIZE + 2 * BORDER  # What the original file covers.
    extra = round(window / side * extra)  # The same extra ground in map pixels.
    full_size = window + 2 * extra
    shrinks = full_size < len(ground)
    height = cv2.resize(
        ground, (full_size, full_size), interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_CUBIC
    )
    if blur > 0:
        height = _blur(height, blur)

    start = extra + BORDER
    keep = (slice(start, start + MAP_SIZE),) * 2
    low, high = height[keep].min(), height[keep].max()
    height = (height - low) / (high - low) * 255

    down, right = np.gradient(height)
    maps = (
        height,
        np.hypot(down, right),
        cv2.Laplacian(_blur(height, 1), cv2.CV_32F),
        height - _blur(height, 4),
        height - _blur(height, 12),
    )
    # Cut last, so that every map also used the ground around the window.
    return torch.from_numpy(np.stack([one[keep] for one in maps]).astype(np.float32))


def _blur(image: np.ndarray, radius: float) -> np.ndarray:
    return cv2.GaussianBlur(image, (0, 0), radius, borderType=cv2.BORDER_REFLECT_101)
