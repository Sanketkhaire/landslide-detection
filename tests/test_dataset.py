"""Tests for loading images, using tiny images whose values we choose.

pytest gives each test an empty temporary folder called tmp_path.
"""

import cv2
import numpy as np
import pytest
import torch

from landslide_detection.dataset import (
    ImageLoadError,
    LandslideDataset,
    load_pair,
    read_dem,
    read_rgb,
)
from landslide_detection.pairing import ImagePair

HEIGHT, WIDTH = 2, 3  # Different on purpose, so swapping them is noticed.


def save_rgb(path, color=(120, 90, 60), height=HEIGHT, width=WIDTH):
    """Save a one-color image. OpenCV writes blue, green, red."""
    red, green, blue = color
    image = np.full((height, width, 3), (blue, green, red), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


def save_dem(path, values, dtype):
    assert cv2.imwrite(str(path), np.array(values, dtype=dtype))
    return path


def make_pair(folder, dem_values=((1, 2, 3), (4, 5, 6)), dtype=np.uint8, **rgb_options):
    return ImagePair(
        "A",
        save_rgb(folder / "rgb.png", **rgb_options),
        save_dem(folder / "dem.png", dem_values, dtype),
    )


def test_red_image_has_its_values_in_the_red_channel(tmp_path):
    rgb = read_rgb(save_rgb(tmp_path / "red.png", color=(255, 0, 0)))

    assert (rgb[:, :, 0] == 255).all()
    assert (rgb[:, :, 1:] == 0).all()


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (np.uint8, [[0, 1, 2], [100, 254, 255]]),
        (np.uint16, [[0, 1, 850], [851, 40000, 65535]]),
    ],
)
def test_dem_values_survive_loading(tmp_path, dtype, values):
    dem = read_dem(save_dem(tmp_path / "dem.png", values, dtype))
    tensor = load_pair(make_pair(tmp_path, values, dtype))

    assert dem.dtype == dtype
    assert dem.tolist() == values
    assert tensor[3].tolist() == values


def test_pair_becomes_four_channels_in_the_right_order(tmp_path):
    tensor = load_pair(make_pair(tmp_path, color=(120, 90, 60)))

    assert tensor.shape == (4, HEIGHT, WIDTH)
    assert tensor.dtype == torch.float32
    assert tensor[:, 0, 0].tolist() == [120, 90, 60, 1]
    assert tensor[:, 1, 2].tolist() == [120, 90, 60, 6]


def test_different_sizes_are_an_error(tmp_path):
    pair = make_pair(tmp_path, height=4, width=4)

    with pytest.raises(ImageLoadError, match="A: satellite image is"):
        load_pair(pair)


def test_dem_with_color_channels_is_an_error(tmp_path):
    with pytest.raises(ImageLoadError, match="expected 1 DEM channel"):
        read_dem(save_rgb(tmp_path / "dem.png"))


def test_gray_satellite_image_is_an_error(tmp_path):
    path = save_dem(tmp_path / "rgb.png", [[1, 2], [3, 4]], np.uint8)

    with pytest.raises(ImageLoadError, match="expected 3 color channels"):
        read_rgb(path)


def test_nan_in_dem_is_an_error(tmp_path):
    path = save_dem(tmp_path / "dem.tiff", [[1.0, np.nan]], np.float32)

    with pytest.raises(ImageLoadError, match="NaN"):
        read_dem(path)


def test_missing_and_damaged_files_are_errors(tmp_path):
    damaged = tmp_path / "damaged.png"
    damaged.write_text("this is not an image")

    with pytest.raises(ImageLoadError, match="file not found"):
        read_rgb(tmp_path / "missing.png")
    with pytest.raises(ImageLoadError, match="not a readable image"):
        read_rgb(damaged)


def test_dataset_returns_image_and_label_separately(tmp_path):
    pair = make_pair(tmp_path)
    dataset = LandslideDataset([pair, pair], labels=[1, 0])

    image, label = dataset[0]

    assert len(dataset) == 2
    assert image.shape == (4, HEIGHT, WIDTH)
    assert label.item() == 1
    assert dataset[1][1].item() == 0


def test_bad_labels_are_errors(tmp_path):
    pair = make_pair(tmp_path)

    with pytest.raises(ValueError, match="1 pairs but 2 labels"):
        LandslideDataset([pair], labels=[1, 0])
    with pytest.raises(ValueError, match="Labels must be 0"):
        LandslideDataset([pair], labels=[2])


def test_transform_changes_the_image_but_not_the_label(tmp_path):
    pair = make_pair(tmp_path)
    plain = LandslideDataset([pair], labels=[1])
    changed = LandslideDataset([pair], labels=[1], transform=lambda image: image + 1)

    assert torch.equal(plain[0][0], plain[0][0])
    assert torch.equal(changed[0][0], plain[0][0] + 1)
    assert changed[0][1].item() == 1
