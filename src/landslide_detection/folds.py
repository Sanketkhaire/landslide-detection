"""Divide the development photos into 5 folds, once.

Development photos are the old training and validation photos together. The test
photos are not in the fold file. Each fold is used once for validation, while the
other four train the model. So every development photo gets one honest prediction.

Photos that overlap stay in one fold, and every fold has a similar landslide share.

Create the fold file with:
    uv run python -m landslide_detection.folds
"""

import argparse
import csv
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from landslide_detection.split import SplitError, SplitRow, file_hash, load_split

FOLDS = 5
COLUMNS = ("sample_id", "fold")


def development_rows(rows: Iterable[SplitRow]) -> list[SplitRow]:
    """Leave out the test photos."""
    return [row for row in rows if row.part in ("training", "validation")]


def make_folds(rows: list[SplitRow], seed: int = 0) -> list[int]:
    """Return a fold from 1 to 5 for each development photo."""
    if any(row.part == "test" for row in rows):
        raise SplitError("Test photos must not be in the folds")
    labels, groups = [row.label for row in rows], [row.group for row in rows]
    folds = np.zeros(len(rows), dtype=int)
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
    for fold, (_, validation) in enumerate(splitter.split(labels, labels, groups), start=1):
        folds[validation] = fold
    return folds.tolist()


def save_folds(rows: list[SplitRow], folds: list[int], path: Path) -> None:
    """Write the folds, but never replace a file that already exists."""
    with path.open("x", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows((row.sample_id, fold) for row, fold in zip(rows, folds, strict=True))


def load_folds(split_file: Path, fold_file: Path) -> tuple[list[SplitRow], list[int]]:
    """Return the development photos and their folds, after checking both files."""
    rows = development_rows(load_split(split_file))
    with fold_file.open(newline="") as file:
        saved = [(row["sample_id"], int(row["fold"])) for row in csv.DictReader(file)]
    if [sample_id for sample_id, _ in saved] != [row.sample_id for row in rows]:
        raise SplitError("The fold file must hold exactly the development photos, in split order")
    folds = [fold for _, fold in saved]
    if set(folds) != set(range(1, FOLDS + 1)):
        raise SplitError(f"Expected folds 1 to {FOLDS}, found {sorted(set(folds))}")
    fold_of_group = {}
    for row, fold in zip(rows, folds, strict=True):
        if fold_of_group.setdefault(row.group, fold) != fold:
            raise SplitError(f"Group {row.group} is in more than one fold")
    return rows, folds


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the 5 folds.")
    parser.add_argument("--split", type=Path, default=Path("splits/split.csv"))
    parser.add_argument("--output", type=Path, default=Path("splits/folds.csv"))
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()

    rows = development_rows(load_split(options.split))
    save_folds(rows, make_folds(rows, options.seed), options.output)
    rows, folds = load_folds(options.split, options.output)
    photos = Counter(folds)
    landslides = Counter(fold for row, fold in zip(rows, folds, strict=True) if row.label == 1)
    for fold in sorted(photos):
        print(f"Fold {fold}: {photos[fold]} photos, {landslides[fold]} landslides")
    print(f"Saved {options.output}, SHA-256 {file_hash(options.output)}")


if __name__ == "__main__":
    main()
