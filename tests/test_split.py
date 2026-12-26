"""Tests for the training, validation and test split, using made-up IDs."""

from collections import Counter, defaultdict
from dataclasses import replace

import cv2
import numpy as np
import pytest

from landslide_detection.pairing import ImagePair
from landslide_detection.split import (
    SplitError,
    check_split,
    file_hash,
    find_groups,
    has_blank_dem,
    load_overlaps,
    load_split,
    make_split,
    save_split,
)

# 100 landslides (L000 to L099) and 250 others (N000 to N249).
LABELS = {f"L{i:03}": 1 for i in range(100)} | {f"N{i:03}": 0 for i in range(250)}
# Landslides 0-1, 2-3, ... 38-39 overlap in pairs, and 40 to 45 form a chain.
OVERLAPS = [(f"L{i:03}", f"L{i + 1:03}") for i in range(0, 40, 2)]
OVERLAPS += [(f"L{i:03}", f"L{i + 1:03}") for i in range(40, 45)]


def test_connected_photos_form_one_group():
    groups = find_groups(["A", "B", "C", "D"], [("C", "B"), ("A", "B")])

    assert groups == {"A": ["A", "B", "C"], "D": ["D"]}


@pytest.mark.parametrize("seed", range(20))
def test_overlapping_photos_stay_together(seed):
    rows = make_split(LABELS, OVERLAPS, seed)

    parts = defaultdict(set)
    for row in rows:
        parts[row.group].add(row.part)
    assert all(len(group_parts) == 1 for group_parts in parts.values())
    part_of = {row.sample_id: row.part for row in rows}
    assert all(part_of[first] == part_of[second] for first, second in OVERLAPS)


def test_every_photo_is_used_once_with_its_own_label():
    rows = make_split(LABELS, OVERLAPS)

    assert len(rows) == len(LABELS)
    assert {row.sample_id: row.label for row in rows} == LABELS


def test_each_class_is_split_64_16_20():
    counts = Counter((row.label, row.part) for row in make_split(LABELS, OVERLAPS))

    assert counts == {
        (1, "training"): 64,
        (1, "validation"): 16,
        (1, "test"): 20,
        (0, "training"): 160,
        (0, "validation"): 40,
        (0, "test"): 50,
    }


def test_same_seed_gives_the_same_split_in_any_input_order():
    backward = dict(reversed(LABELS.items()))

    assert make_split(LABELS, OVERLAPS, 1) == make_split(backward, OVERLAPS[::-1], 1)
    assert make_split(LABELS, OVERLAPS, 1) != make_split(LABELS, OVERLAPS, 2)


def test_group_with_both_classes_is_an_error():
    with pytest.raises(SplitError, match="both classes"):
        make_split(LABELS, [("L000", "N000")])


def test_unknown_photo_in_overlaps_is_an_error():
    with pytest.raises(SplitError, match="unknown photo: X"):
        make_split(LABELS, [("L000", "X")])


def test_check_finds_separated_and_repeated_photos():
    rows = make_split(LABELS, OVERLAPS)
    first = rows[0]
    other_part = "test" if first.part == "training" else "training"

    with pytest.raises(SplitError, match="L000 and L001 overlap"):
        check_split([replace(first, part=other_part), *rows[1:]], OVERLAPS)
    with pytest.raises(SplitError, match="L000 appears 2 times"):
        check_split([first, *rows], OVERLAPS)
    with pytest.raises(SplitError, match="test does not contain both classes"):
        check_split([row for row in rows if row.part != "test"], [])


def test_saved_split_loads_unchanged_and_is_never_replaced(tmp_path):
    rows = make_split(LABELS, OVERLAPS)
    path = tmp_path / "splits" / "split.csv"
    save_split(rows, path)
    before = file_hash(path)

    assert load_split(path) == rows
    with pytest.raises(FileExistsError):
        save_split(make_split(LABELS, OVERLAPS, seed=1), path)
    assert file_hash(path) == before


def test_overlap_file_is_read_as_pairs(tmp_path):
    path = tmp_path / "overlaps.csv"
    path.write_text("photo_a,photo_b,pixel_match\nA,B,1.0\nB,C,0.99\n")

    assert load_overlaps(path) == [("A", "B"), ("B", "C")]


@pytest.mark.parametrize(("values", "blank"), [([[0, 0], [0, 0]], True), ([[0, 0], [0, 1]], False)])
def test_blank_dem_is_detected(tmp_path, values, blank):
    path = tmp_path / "dem.png"
    assert cv2.imwrite(str(path), np.array(values, dtype=np.uint8))

    assert has_blank_dem(ImagePair("A", path, path)) is blank
