"""Tests for the terrain maps, using ground whose shape we know."""

import cv2
import numpy as np
import pytest
import torch

from landslide_detection.terrain import (
    MAP_NAMES,
    MAP_SIZE,
    photo_window,
    square_crop,
    terrain_maps,
)

HEIGHT, SLOPE, CURVATURE, SMALL, LARGE = range(5)


def as_file(ground: np.ndarray) -> np.ndarray:
    """Save heights like the real files: whole numbers, stretched to 0 to 255."""
    ground = (ground - ground.min()) / (ground.max() - ground.min()) * 255
    return np.round(ground).astype(np.uint8)


def bump(size: int, row=0.5, column=0.5) -> np.ndarray:
    """A round hill on a hillside. The place is a share of the size."""
    down, right = (np.mgrid[:size, :size] + 0.5) / size
    hill = np.exp(-((down - row) ** 2 + (right - column) ** 2) / 0.01)
    return hill + down


def test_square_crop_keeps_the_center():
    image = np.arange(5 * 9).reshape(5, 9)
    assert square_crop(image).tolist() == image[:, 2:7].tolist()
    assert square_crop(image.T).tolist() == image.T[2:7].tolist()


def test_an_even_hillside_has_one_slope_and_no_other_shape():
    down, right = np.mgrid[:150, :150]
    maps = terrain_maps((down + 2 * right).astype(np.float32))

    assert maps.shape == (len(MAP_NAMES), MAP_SIZE, MAP_SIZE) and maps.dtype == torch.float32
    assert maps[HEIGHT].min() == 0 and maps[HEIGHT].max() == 255
    # From the highest to the lowest corner: 255 = (1 + 2) parts x 127 steps.
    part = 255 / (3 * (MAP_SIZE - 1))
    assert maps[SLOPE].numpy() == pytest.approx(np.hypot(part, 2 * part), rel=0.01)
    # Also true at the border, so no false frame is drawn there.
    assert maps[CURVATURE:].abs().max() < 0.05


def test_signs_and_places_of_a_bump():
    maps = terrain_maps(as_file(bump(200, row=0.3, column=0.6)))
    # The window is 128 of 148 pixels wide and starts at pixel 10.
    row, column = round(0.3 * 148 - 10), round(0.6 * 148 - 10)

    assert maps[CURVATURE, row, column] < 0  # A bump.
    for name in (SMALL, LARGE):
        highest = divmod(int(maps[name].argmax()), MAP_SIZE)
        assert highest == pytest.approx((row, column), abs=3)
    assert maps[LARGE].max() > 2 * maps[SMALL].max()  # Compared with a wider area.


def test_tall_and_wide_files_are_cropped_not_squeezed():
    ground = np.pad(bump(120), ((0, 0), (30, 30)), mode="edge")
    assert torch.equal(terrain_maps(ground), terrain_maps(bump(120)))


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_maps_turn_with_the_ground(turns):
    dem = as_file(bump(160, row=0.3, column=0.6))
    turned_later = terrain_maps(dem).rot90(turns, dims=(1, 2))
    turned_first = terrain_maps(np.rot90(dem, turns).copy())
    assert (turned_first - turned_later).abs().max() < 0.01


def test_blur_hides_rounding_marks_and_the_size_of_the_file():
    large = as_file(bump(400))
    small = as_file(cv2.resize(bump(400), (70, 70), interpolation=cv2.INTER_AREA))

    def difference(blur):
        one, other = terrain_maps(large, blur)[CURVATURE], terrain_maps(small, blur)[CURVATURE]
        return float((one - other).std() / one.std())

    assert difference(4.5) < 0.1
    assert difference(0) > 3 * difference(4.5)


def test_blank_dem_is_an_error():
    with pytest.raises(ValueError, match="blank"):
        terrain_maps(np.zeros((50, 50), np.uint8))


def test_photo_window_shows_the_same_ground_as_the_maps():
    ground = as_file(bump(148, row=0.35, column=0.6))
    ground = np.pad(ground, ((0, 0), (20, 20)), mode="edge")
    photo = photo_window(np.stack([ground, ground, 255 - ground], axis=2), MAP_SIZE)
    height = terrain_maps(ground, blur=0)[HEIGHT]

    assert photo.shape == (3, MAP_SIZE, MAP_SIZE)
    assert np.corrcoef(photo[0].flatten(), height.flatten())[0, 1] > 0.9999
    # Moving the photo by 3 pixels must fit worse.
    moved = photo[0].roll(3, dims=1)
    assert np.corrcoef(moved.flatten(), height.flatten())[0, 1] < 0.999
    assert torch.equal(photo[2], 255 - photo[0])
