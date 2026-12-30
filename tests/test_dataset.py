"""Tests for loading images, using tiny images whose values we choose.

pytest gives each test an empty temporary folder called tmp_path.
"""

import cv2
import numpy as np
import pytest
import torch

from landslide_detection.dataset import (
    DEM_SIZE,
    IMAGE_SIZE,
    SMOOTH_DEM_SIZE,
    TERRAIN_FORMS,
    ImageLoadError,
    LandslideDataset,
    StoredPhotos,
    load_pair,
    read_dem,
    read_rgb,
    resize,
    steepness,
    stretch,
)
from landslide_detection.pairing import ImagePair

SIZE = 3  # Images saved at this size are not changed by resizing to it.
DEM_VALUES = ((1, 2, 3), (4, 5, 6), (7, 8, 9))


def save_rgb(path, color=(120, 90, 60), height=SIZE, width=SIZE):
    """Save a one-color image. OpenCV writes blue, green, red."""
    red, green, blue = color
    image = np.full((height, width, 3), (blue, green, red), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


def save_dem(path, values, dtype):
    assert cv2.imwrite(str(path), np.array(values, dtype=dtype))
    return path


def make_pair(folder, dem_values=DEM_VALUES, dtype=np.uint8, **rgb_options):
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
        (np.uint8, [[0, 1, 2], [100, 101, 102], [253, 254, 255]]),
        (np.uint16, [[0, 1, 2], [850, 851, 852], [40000, 65534, 65535]]),
    ],
)
def test_dem_values_survive_loading(tmp_path, dtype, values):
    dem = read_dem(save_dem(tmp_path / "dem.png", values, dtype))

    assert dem.dtype == dtype
    assert dem.tolist() == values


def test_pair_becomes_four_channels_in_the_right_order(tmp_path):
    tensor = load_pair(make_pair(tmp_path, color=(120, 90, 60)), size=SIZE)

    assert tensor.shape == (4, SIZE, SIZE)
    assert tensor.dtype == torch.float32
    for channel, value in zip(tensor[:3], (120, 90, 60), strict=True):
        assert torch.allclose(channel, torch.tensor(float(value)))
    assert tensor[3, 0, 0] == 0  # The lowest DEM value is at the top left.
    assert tensor[3, 2, 2] == 255  # The highest is at the bottom right.


def test_enlarging_blends_neighboring_pixels():
    row = np.array([[10, 20]], dtype=np.uint8)

    resized = resize(row, 4)

    assert resized.shape == (1, 4, 4)
    assert resized[0, 0].tolist() == [10, 12.5, 17.5, 20]


def test_shrinking_blends_all_pixels_instead_of_skipping_some():
    stripes = np.zeros((40, 40), dtype=np.uint8)
    stripes[:, ::4] = 200  # One bright column in every four; the average is 50.

    resized = resize(stripes, 10)

    assert torch.allclose(resized[:, :, 2:-2], torch.tensor(50.0), atol=1)


def center_of(channel):
    """Return the average (row, column) of the bright pixels."""
    rows, columns = torch.nonzero(channel > 127, as_tuple=True)
    return rows.float().mean().item(), columns.float().mean().item()


@pytest.mark.parametrize("scale", [2, 4])
@pytest.mark.parametrize("size", [16, 64, 256])
def test_photo_and_dem_stay_aligned_after_resizing(tmp_path, scale, size):
    dem = np.zeros((20, 24), dtype=np.uint8)
    dem[3:8, 14:20] = 255  # Off center, so a flip or swap is noticed.
    photo = np.kron(dem, np.ones((scale, scale), dtype=np.uint8))
    assert cv2.imwrite(str(tmp_path / "rgb.png"), np.dstack([photo] * 3))
    pair = ImagePair("A", tmp_path / "rgb.png", save_dem(tmp_path / "dem.png", dem, np.uint8))

    tensor = load_pair(pair, size=size)

    expected = (5.5 / 20 * size - 0.5, 17 / 24 * size - 0.5)
    assert tensor.shape == (4, size, size)
    assert center_of(tensor[0]) == pytest.approx(expected, abs=0.6)
    assert center_of(tensor[3]) == pytest.approx(expected, abs=0.6)


def cliff(size):
    """Return low ground on the left and high ground on the right."""
    dem = np.zeros((size, size), dtype=np.uint8)
    dem[:, size // 2 :] = 200
    return dem


def steepest_step(channel):
    """Return the largest change between side-by-side pixels; blur lowers it."""
    return channel.diff(dim=1).abs().max().item()


def test_small_and_large_dems_end_up_similarly_blurry(tmp_path):
    dems = [cliff(size) for size in (48, 64, 96, 192)]
    straight = [steepest_step(resize(dem, IMAGE_SIZE)[0]) for dem in dems]
    loaded = [steepest_step(load_pair(make_pair(tmp_path, dem))[3]) for dem in dems]

    assert max(straight) / min(straight) == pytest.approx(4)
    # Not exactly 1, because shrinking a large DEM adds a little blur of its own.
    assert max(loaded) / min(loaded) < 1.4


def test_stretch_keeps_the_order_and_proportions():
    stretched = stretch(torch.tensor([[250.0, 10.0, 130.0]]))

    assert stretched.tolist() == [[255, 0, 127.5]]


@pytest.mark.parametrize("dem_size", [48, 100, 300])
def test_every_dem_ends_up_with_the_same_range(tmp_path, dem_size):
    dem = np.full((dem_size, dem_size), 100, dtype=np.uint8)
    dem[5, 5], dem[20, 30] = 0, 255  # Single pixels, which shrinking averages away.

    channel = load_pair(make_pair(tmp_path, dem))[3]

    assert channel.min() == 0
    assert channel.max() == pytest.approx(255)


def test_16_bit_dem_gives_the_same_result_as_8_bit(tmp_path):
    dem = np.array(DEM_VALUES)
    eight_bit = load_pair(make_pair(tmp_path, dem, np.uint8))
    sixteen_bit = load_pair(make_pair(tmp_path, dem * 5000 + 1000, np.uint16))

    assert torch.allclose(eight_bit, sixteen_bit, atol=0.01)


@pytest.mark.parametrize("value", [0, 77, 255, 40001])
def test_blank_dem_stays_blank(tmp_path, value):
    blank = np.full((50, 50), value)

    assert (load_pair(make_pair(tmp_path, blank, np.uint16))[3] == 0).all()


def test_extra_dem_steps_do_not_change_the_photo(tmp_path):
    photo = np.dstack([cliff(192)] * 3)
    pair = make_pair(tmp_path, cliff(48))
    assert cv2.imwrite(str(pair.rgb_path), photo)

    assert torch.equal(load_pair(pair)[:3], resize(photo, IMAGE_SIZE))


def test_steepness_worked_out_by_hand():
    down, right = torch.meshgrid(torch.arange(5.0), torch.arange(6.0), indexing="ij")
    hill = 100 + 4 * down + 3 * right

    # Each step changes the height by 4 downward and 3 to the right: √(4² + 3²) = 5.
    assert torch.allclose(steepness(hill), torch.full((5, 6), 5.0))


def test_steepness_turns_and_flips_with_the_ground():
    dem = torch.rand(8, 8, generator=torch.Generator().manual_seed(0))

    assert torch.allclose(steepness(dem.rot90()), steepness(dem).rot90())
    assert torch.allclose(steepness(dem.flip(1)), steepness(dem).flip(1))


@pytest.mark.parametrize(
    ("terrain", "size"), [("steepness", DEM_SIZE), ("smooth_steepness", SMOOTH_DEM_SIZE)]
)
def test_an_even_hill_is_equally_steep_everywhere(tmp_path, terrain, size):
    hill = np.tile(np.arange(size) * 1000, (size, 1))

    channel = load_pair(make_pair(tmp_path, hill, np.uint16), terrain=terrain)[3]

    # From 0 to 255 in size - 1 steps. The edges must not look flatter than the middle.
    even = torch.full((IMAGE_SIZE, IMAGE_SIZE), 255 / (size - 1))
    assert torch.allclose(channel, even, atol=0.001)


def test_smooth_steepness_hides_the_false_steps_of_whole_numbers(tmp_path):
    down, right = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
    ground = 60 * right + 25 * np.sin(4 * down)  # A smooth hill.
    exact = make_pair(tmp_path, ground * 200, np.uint16)
    (tmp_path / "rounded").mkdir()
    rounded = make_pair(tmp_path / "rounded", ground.round(), np.uint8)

    def error(terrain):
        maps = [load_pair(pair, terrain=terrain)[3] for pair in (exact, rounded)]
        return ((maps[0] - maps[1]).std() / maps[0].mean()).item()

    assert error("smooth_steepness") < error("steepness") / 2


def test_steepness_marks_the_cliff_and_keeps_the_photo(tmp_path):
    pair = make_pair(tmp_path, cliff(48))
    height, steep = load_pair(pair), load_pair(pair, terrain="steepness")

    assert steep.shape == height.shape
    assert torch.equal(steep[:3], height[:3])
    # The two small pixels at the cliff each see half of the 255 step, so 127.5.
    assert torch.allclose(steep[3, :, 126:130], torch.tensor(127.5))
    assert (steep[3, :, :116] == 0).all() and (steep[3, :, 140:] == 0).all()


@pytest.mark.parametrize("terrain", ["steepness", "smooth_steepness"])
def test_blank_dem_has_no_steepness(tmp_path, terrain):
    pair = make_pair(tmp_path, np.full((50, 50), 77))

    assert (load_pair(pair, terrain=terrain)[3] == 0).all()


def test_unknown_terrain_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="Unknown terrain 'slope'"):
        load_pair(make_pair(tmp_path), terrain="slope")


def test_dataset_uses_the_chosen_terrain(tmp_path):
    pair = make_pair(tmp_path, cliff(48))

    for terrain in TERRAIN_FORMS:
        image, _ = LandslideDataset([pair], labels=[1], terrain=terrain)[0]
        assert torch.equal(image, load_pair(pair, terrain=terrain))
    assert torch.equal(LandslideDataset([pair], labels=[1])[0][0], load_pair(pair, terrain="height"))


def test_different_shapes_are_an_error(tmp_path):
    wide_dem = [[1, 2, 3], [4, 5, 6]]

    with pytest.raises(ImageLoadError, match="A: satellite image is"):
        load_pair(make_pair(tmp_path, wide_dem, height=4, width=4))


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
    assert image.shape == (4, IMAGE_SIZE, IMAGE_SIZE)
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


def test_stored_photos_match_the_dataset_and_stay_unchanged():
    images = [torch.full((4, 2, 2), float(i)) for i in range(20)]
    dataset = [(image, torch.tensor(i % 2.0)) for i, image in enumerate(images)]

    stored = StoredPhotos(dataset, transform=lambda image: image + 100)

    assert len(stored) == 20
    for _ in range(2):  # A second epoch must start from the original images again.
        for i in range(20):
            image, label = stored[i]
            assert (image == i + 100).all()
            assert label == i % 2


def test_stored_photos_get_a_new_random_change_each_time():
    changes = iter([1, 2])
    stored = StoredPhotos(
        [(torch.zeros(4, 2, 2), torch.tensor(1.0))], transform=lambda image: image + next(changes)
    )

    assert stored[0][0].max() == 1
    assert stored[0][0].max() == 2
