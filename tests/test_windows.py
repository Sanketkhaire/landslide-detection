import cv2
import numpy as np
import pytest
import torch

from landslide_detection.dataset import ImageLoadError
from landslide_detection.windows import (
    SAFE_DISTANCE,
    Place,
    centered_windows,
    count_kinds,
    grid_windows,
    load_place,
    window_images,
)


def make_place(height=300, width=400, seed=0):
    """Two noisy pictures without a landslide. Noise, so that no block is empty."""
    numbers = np.random.default_rng(seed)
    before, after = numbers.integers(0, 256, (2, height, width, 3), dtype=np.uint8)
    return Place("test", before, after, np.zeros((height, width), dtype=bool))


def test_windows_lie_side_by_side_inside_the_picture():
    windows = grid_windows(make_place(200, 390), side=100)
    assert [(w.top, w.left) for w in windows] == [
        (0, 0), (0, 100), (0, 200), (100, 0), (100, 100), (100, 200),
    ]  # fmt: skip
    assert {w.kind for w in windows} == {"none"}


def test_five_percent_inside_an_outline_makes_a_landslide():
    place = make_place()
    place.outline[0:5, 0:100] = True  # Exactly 5% of the first window.
    place.outline[0:5, 200:300] = True
    place.outline[0, 200] = False  # One pixel less than 5% of the third window.
    windows = grid_windows(place, side=100)
    assert windows[0].share == pytest.approx(0.05)
    assert [w.kind for w in windows[:3]] == ["landslide", "between", "between"]


def test_a_window_near_an_outline_is_not_a_clean_example():
    for distance, kind in ((SAFE_DISTANCE, "between"), (SAFE_DISTANCE + 1, "none")):
        place = make_place()
        # The last column of the first window is 99.
        place.outline[50, 99 + distance] = True
        assert grid_windows(place, side=100)[0].kind == kind


@pytest.mark.parametrize("picture", ["before", "after"])
def test_a_window_without_a_picture_is_empty(picture):
    place = make_place()
    getattr(place, picture)[16:32, 112:128] = (7, 8, 9)
    place.outline[0:100, 100:200] = True  # Empty wins over landslide.
    windows = grid_windows(place, side=100)
    assert windows[1].kind == "empty"
    assert count_kinds(windows)["empty"] == 1


def test_one_color_channel_without_variation_is_not_empty():
    place = make_place()
    place.after[..., 0] = 0
    assert count_kinds(grid_windows(place, side=100))["empty"] == 0


def test_before_and_after_show_the_same_ground():
    place = make_place()
    for picture in (place.before, place.after):
        picture[:] = 10
        picture[110:120, 230:250] = (200, 100, 50)  # Red, green, blue, away from the middle.
    window = next(w for w in grid_windows(place, side=100) if (w.top, w.left) == (100, 200))
    before, after = (window_images(p, [window])[0] for p in (place.before, place.after))
    assert before.shape == (3, 256, 256)
    assert torch.equal(before, after)
    # Rows 10 to 20 and columns 30 to 50 of 100 become 26 to 51 and 77 to 128 of 256.
    assert before[:, 38, 102].tolist() == pytest.approx([200, 100, 50])
    assert before[:, 102, 38].tolist() == pytest.approx([10, 10, 10])


def test_centered_windows_follow_the_landslides():
    place = make_place()
    place.outline[130:170, 180:240] = True  # Middle at row 149.5 and column 209.5.
    place.outline[0:30, 370:400] = True  # In the corner, so its window moves inside.
    place.outline[140:170, 250:280] = True  # Close to the first one: no second window.
    place.outline[280:282, 10:12] = True  # Too small: less than 5% of a window.
    windows = centered_windows(place, side=100)
    assert [(w.top, w.left) for w in windows] == [(100, 160), (0, 300)]
    assert {w.kind for w in windows} == {"landslide"}


def test_centered_windows_need_a_large_enough_picture():
    place = make_place(90, 400)
    place.outline[:] = True
    assert centered_windows(place, side=100) == []


def save_place(folder, before, after, outline):
    folder.mkdir()
    cv2.imwrite(str(folder / "im1.png"), before[..., ::-1])  # OpenCV writes blue first.
    cv2.imwrite(str(folder / "im2.png"), after[..., ::-1])
    cv2.imwrite(str(folder / "ref.png"), outline)
    return folder


def test_loading_keeps_before_after_colors_and_outline(tmp_path):
    made = make_place(40, 60)
    outline = np.zeros((40, 60), dtype=np.uint8)
    outline[5:9, 20:40] = 255
    place = load_place(save_place(tmp_path / "A_B", made.before, made.after, outline))
    assert place.name == "A_B"
    assert np.array_equal(place.before, made.before)
    assert np.array_equal(place.after, made.after)
    assert np.array_equal(place.outline, outline == 255)


def test_loading_refuses_files_that_do_not_fit(tmp_path):
    made = make_place(40, 60)
    outline = np.zeros((40, 60), dtype=np.uint8)
    with pytest.raises(ImageLoadError, match="different sizes"):
        load_place(save_place(tmp_path / "a", made.before, made.after[:-1], outline))
    with pytest.raises(ImageLoadError, match="different sizes"):
        load_place(save_place(tmp_path / "b", made.before, made.after, outline[:-1]))
    outline[3, 3] = 128
    with pytest.raises(ImageLoadError, match="0 and 255"):
        load_place(save_place(tmp_path / "c", made.before, made.after, outline))
