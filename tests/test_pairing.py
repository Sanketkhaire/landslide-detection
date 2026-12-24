"""Tests for matching satellite images with DEMs.

Pairing only looks at file paths, so these tests use made-up paths and need no
real images.
"""

from pathlib import Path

import pytest

from landslide_detection.pairing import PairingError, pair_by_id


def make_paths(folder: str, *names: str) -> list[Path]:
    return [Path(folder) / name for name in names]


def test_files_in_different_orders_are_paired_by_id():
    rgb = make_paths("rgb", "C.png", "A.png", "B.png")
    dem = make_paths("dem", "B.png", "C.png", "A.png")

    pairs = pair_by_id(rgb, dem)

    assert [(p.sample_id, p.rgb_path, p.dem_path) for p in pairs] == [
        ("A", Path("rgb/A.png"), Path("dem/A.png")),
        ("B", Path("rgb/B.png"), Path("dem/B.png")),
        ("C", Path("rgb/C.png"), Path("dem/C.png")),
    ]


def test_missing_dem_is_reported():
    rgb = make_paths("rgb", "A.png", "B.png", "C.png")
    dem = make_paths("dem", "A.png", "C.png")

    with pytest.raises(PairingError, match="B: satellite image has no DEM"):
        pair_by_id(rgb, dem)


def test_missing_satellite_image_is_reported():
    rgb = make_paths("rgb", "A.png")
    dem = make_paths("dem", "A.png", "B.png")

    with pytest.raises(PairingError, match="B: DEM has no satellite image"):
        pair_by_id(rgb, dem)


def test_duplicate_satellite_image_is_reported():
    rgb = make_paths("rgb", "A.png", "A.jpg")
    dem = make_paths("dem", "A.png")

    with pytest.raises(PairingError, match="A: more than one satellite image"):
        pair_by_id(rgb, dem)


def test_duplicate_dem_is_reported():
    rgb = make_paths("rgb", "A.png")
    dem = make_paths("dem", "A.png", "A.tif")

    with pytest.raises(PairingError, match="A: more than one DEM"):
        pair_by_id(rgb, dem)


def test_all_problems_are_reported_together():
    rgb = make_paths("rgb", "A.png", "A.jpg", "B.png")
    dem = make_paths("dem", "A.png", "D.png")

    with pytest.raises(PairingError) as error:
        pair_by_id(rgb, dem)

    message = str(error.value)
    assert "A: more than one satellite image" in message
    assert "B: satellite image has no DEM" in message
    assert "D: DEM has no satellite image" in message


def test_no_files_is_an_error():
    with pytest.raises(PairingError, match="No files were given"):
        pair_by_id([], [])
