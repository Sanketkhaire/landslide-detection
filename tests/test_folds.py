"""Tests for the 5 folds."""

from collections import Counter
from pathlib import Path

import pytest

from landslide_detection.folds import development_rows, load_folds, make_folds, save_folds
from landslide_detection.split import SplitError, SplitRow, load_split, save_split

SPLITS = Path(__file__).parent.parent / "splits"


def make_rows(groups=60, photos_per_group=3) -> list[SplitRow]:
    """Every third group has landslides. The last 10 groups are test photos."""
    return [
        SplitRow(
            f"p{group:02}_{photo}",
            int(group % 3 == 0),
            f"g{group:02}",
            "test" if group >= groups - 10 else ("training", "validation")[group % 2],
        )
        for group in range(groups)
        for photo in range(photos_per_group)
    ]


def test_folds_keep_groups_together_and_classes_balanced():
    rows = development_rows(make_rows())
    folds = make_folds(rows)

    assert len(rows) == 150 and {row.part for row in rows} == {"training", "validation"}
    assert set(folds) == {1, 2, 3, 4, 5}
    assert len({(row.group, fold) for row, fold in zip(rows, folds)}) == 50
    landslides = Counter(fold for row, fold in zip(rows, folds) if row.label)
    assert max(landslides.values()) - min(landslides.values()) <= 3  # One group.
    assert make_folds(rows) == folds
    assert make_folds(rows, seed=1) != folds


def test_test_photos_are_refused():
    with pytest.raises(SplitError, match="Test photos"):
        make_folds(make_rows())


def test_saved_folds_load_unchanged_and_are_never_replaced(tmp_path):
    save_split(make_rows(), tmp_path / "split.csv")
    rows = development_rows(make_rows())
    folds = make_folds(rows)
    save_folds(rows, folds, tmp_path / "folds.csv")

    assert load_folds(tmp_path / "split.csv", tmp_path / "folds.csv") == (rows, folds)
    with pytest.raises(FileExistsError):
        save_folds(rows, folds, tmp_path / "folds.csv")


def test_wrong_fold_files_are_found(tmp_path):
    save_split(make_rows(), tmp_path / "split.csv")
    rows = development_rows(make_rows())
    folds = make_folds(rows)

    save_folds(rows[:-1], folds[:-1], tmp_path / "missing.csv")
    with pytest.raises(SplitError, match="exactly the development photos"):
        load_folds(tmp_path / "split.csv", tmp_path / "missing.csv")

    split_group = [folds[0] % 5 + 1, *folds[1:]]
    save_folds(rows, split_group, tmp_path / "separated.csv")
    with pytest.raises(SplitError, match="more than one fold"):
        load_folds(tmp_path / "split.csv", tmp_path / "separated.csv")

    save_folds(rows, [min(fold, 4) for fold in folds], tmp_path / "four.csv")
    with pytest.raises(SplitError, match="folds 1 to 5"):
        load_folds(tmp_path / "split.csv", tmp_path / "four.csv")


def test_the_real_fold_file_fits_the_real_split():
    rows, folds = load_folds(SPLITS / "split.csv", SPLITS / "folds.csv")

    test_ids = {row.sample_id for row in load_split(SPLITS / "split.csv") if row.part == "test"}
    assert len(rows) == 2216 and len(test_ids) == 554
    assert test_ids.isdisjoint(row.sample_id for row in rows)
    assert folds == make_folds(rows)
