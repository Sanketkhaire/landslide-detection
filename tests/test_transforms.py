"""Tests for augmentation.

The marker is an L shape. It looks different after every flip and turn, so a
wrong movement cannot go unnoticed.
"""

import itertools

import pytest
import torch

from landslide_detection.transforms import (
    Geometry,
    TrainingAugmentation,
    adjust_color,
    apply_geometry,
)

SIZE = 10
# (row, column) positions of the L. It sits near the center, because a shift fills
# the gap with a mirrored copy of whatever is close to the edge.
MARKER = [(4, 4), (5, 4), (6, 4), (6, 5)]


def make_marked_image() -> torch.Tensor:
    """Put the same L in all channels: 200 on 100 in RGB, 900 on 800 in the DEM."""
    image = torch.full((4, SIZE, SIZE), 100.0)
    image[3] = 800
    for row, column in MARKER:
        image[:3, row, column] = 200
        image[3, row, column] = 900
    return image


def marker_positions(channel: torch.Tensor, value: float) -> set[tuple[int, int]]:
    return {tuple(position) for position in (channel == value).nonzero().tolist()}


@pytest.mark.parametrize(
    ("geometry", "expected"),
    [
        (Geometry(), {(4, 4), (5, 4), (6, 4), (6, 5)}),
        (Geometry(flip=True), {(4, 5), (5, 5), (6, 5), (6, 4)}),
        (Geometry(quarter_turns=1), {(5, 4), (5, 5), (5, 6), (4, 6)}),
        (Geometry(shift_down=2, shift_right=1), {(6, 5), (7, 5), (8, 5), (8, 6)}),
    ],
)
def test_marker_moves_to_the_same_expected_place_in_rgb_and_dem(geometry, expected):
    moved = apply_geometry(make_marked_image(), geometry)

    for channel in range(3):
        assert marker_positions(moved[channel], 200) == expected
    assert marker_positions(moved[3], 900) == expected


def test_random_changes_keep_rgb_and_dem_aligned():
    augment = TrainingAugmentation(
        max_shift=0.2, color_strength=0, generator=torch.Generator().manual_seed(0)
    )

    for _ in range(100):
        moved = augment(make_marked_image())
        # In every pixel, a marked RGB value must sit on a marked DEM value.
        assert torch.equal(moved[0] == 200, moved[3] == 900)


def test_flips_and_turns_give_eight_different_views():
    image = make_marked_image()
    views = {
        frozenset(marker_positions(apply_geometry(image, Geometry(flip, turns))[3], 900))
        for flip, turns in itertools.product([False, True], range(4))
    }

    assert len(views) == 8


def test_shift_does_not_create_false_cliffs():
    flat_ground = torch.full((4, SIZE, SIZE), 850.0)

    shifted = apply_geometry(flat_ground, Geometry(shift_down=-3, shift_right=2))

    assert shifted.shape == flat_ground.shape
    assert (shifted == 850).all()


def test_color_changes_leave_the_dem_alone():
    image = make_marked_image()

    changed = adjust_color(image, brightness=1.5, contrast=1.2)

    assert torch.equal(changed[3], image[3])
    assert not torch.equal(changed[:3], image[:3])
    assert changed[:3].min() >= 0
    assert changed[:3].max() == 255


def test_same_seed_repeats_and_different_seed_varies():
    def run(seed):
        augment = TrainingAugmentation(generator=torch.Generator().manual_seed(seed))
        return torch.stack([augment(make_marked_image()) for _ in range(5)])

    assert torch.equal(run(1), run(1))
    assert not torch.equal(run(1), run(2))


def test_original_image_is_not_modified():
    image = make_marked_image()

    TrainingAugmentation()(image)

    assert torch.equal(image, make_marked_image())
