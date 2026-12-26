"""Assign every photo to training, validation or test, once.

Photos that overlap show some of the same ground. They form a group, and a
group always stays in one part. Otherwise the model could be tested on ground
it saw during training.

Create the split file with:
    uv run python -m landslide_detection.split
"""

import argparse
import csv
import hashlib
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from landslide_detection.dataset import read_dem
from landslide_detection.pairing import ImagePair, pair_by_id

PARTS = ("training", "validation", "test")
TEST_SHARE = 0.2  # Of all photos.
VALIDATION_SHARE = 0.2  # Of the photos left after removing the test set.
CLASS_FOLDERS = {"landslide": 1, "non-landslide": 0}
COLUMNS = ("sample_id", "label", "group", "part")


class SplitError(ValueError):
    """Raised when a split would be wrong or unfair."""


@dataclass(frozen=True)
class SplitRow:
    """Where one photo belongs."""

    sample_id: str
    label: int  # 1 for landslide, 0 for no landslide.
    group: str  # The first ID in its group; its own ID if nothing overlaps.
    part: str


def find_groups(
    sample_ids: Iterable[str], overlaps: Iterable[tuple[str, str]]
) -> dict[str, list[str]]:
    """Collect connected photos: if A overlaps B and B overlaps C, all three."""
    neighbors = {sample_id: set() for sample_id in sample_ids}
    for first, second in overlaps:
        for sample_id in (first, second):
            if sample_id not in neighbors:
                raise SplitError(f"Overlap list has an unknown photo: {sample_id}")
        neighbors[first].add(second)
        neighbors[second].add(first)

    groups = {}
    seen = set()
    for start in sorted(neighbors):
        if start in seen:
            continue
        seen.add(start)
        members, to_visit = [], [start]
        while to_visit:
            current = to_visit.pop()
            members.append(current)
            for neighbor in neighbors[current] - seen:
                seen.add(neighbor)
                to_visit.append(neighbor)
        groups[start] = sorted(members)
    return groups


def make_split(
    labels: Mapping[str, int], overlaps: Iterable[tuple[str, str]], seed: int = 0
) -> list[SplitRow]:
    """Split each class separately, so every part has a similar landslide share."""
    groups = find_groups(labels, overlaps)
    groups_by_label = defaultdict(list)
    for name, members in groups.items():
        group_labels = {labels[member] for member in members}
        if len(group_labels) > 1:
            raise SplitError(f"Group {name} contains both classes")
        groups_by_label[group_labels.pop()].append(name)

    generator = random.Random(seed)
    rows = []
    for label, names in sorted(groups_by_label.items()):
        total = sum(len(groups[name]) for name in names)
        test_size = round(total * TEST_SHARE)
        space = {
            "test": test_size,
            "validation": round((total - test_size) * VALIDATION_SHARE),
        }
        generator.shuffle(names)
        for name in names:
            size = len(groups[name])
            # A group goes to the first part with enough space for all of it.
            part = next((p for p in space if space[p] >= size), "training")
            if part in space:
                space[part] -= size
            rows += [SplitRow(member, label, name, part) for member in groups[name]]

    rows.sort(key=lambda row: row.sample_id)
    check_split(rows, overlaps)
    return rows


def check_split(rows: Iterable[SplitRow], overlaps: Iterable[tuple[str, str]]) -> None:
    """Raise an error if a photo repeats or overlapping photos are separated."""
    rows = list(rows)
    problems = []
    for sample_id, count in Counter(row.sample_id for row in rows).items():
        if count > 1:
            problems.append(f"{sample_id} appears {count} times")
    for row in rows:
        if row.part not in PARTS or row.label not in (0, 1):
            problems.append(f"{row.sample_id} has part '{row.part}' and label {row.label}")
    for part in PARTS:
        if {row.label for row in rows if row.part == part} != {0, 1}:
            problems.append(f"{part} does not contain both classes")
    part_of = {row.sample_id: row.part for row in rows}
    for first, second in overlaps:
        if first not in part_of or second not in part_of:
            problems.append(f"{first} or {second} is missing from the split")
        elif part_of[first] != part_of[second]:
            problems.append(f"{first} and {second} overlap but are in different parts")
    if problems:
        raise SplitError("The split has problems:\n- " + "\n- ".join(problems))


def save_split(rows: Iterable[SplitRow], path: Path) -> None:
    """Write the split, but never replace one that already exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="") as file:  # "x" stops if the file exists.
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows((row.sample_id, row.label, row.group, row.part) for row in rows)


def load_split(path: Path) -> list[SplitRow]:
    with path.open(newline="") as file:
        return [
            SplitRow(row["sample_id"], int(row["label"]), row["group"], row["part"])
            for row in csv.DictReader(file)
        ]


def load_overlaps(path: Path) -> list[tuple[str, str]]:
    with path.open(newline="") as file:
        return [(row["photo_a"], row["photo_b"]) for row in csv.DictReader(file)]


def file_hash(path: Path) -> str:
    """Return a fingerprint that changes if the file changes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def find_pairs(data_folder: Path) -> dict[str, list[ImagePair]]:
    """Find the photo and DEM pairs of each class."""
    return {
        name: pair_by_id(
            (data_folder / name / "image").glob("*.png"),
            (data_folder / name / "dem").glob("*.png"),
        )
        for name in CLASS_FOLDERS
    }


def has_blank_dem(pair: ImagePair) -> bool:
    """A DEM with one value everywhere holds no terrain information."""
    dem = read_dem(pair.dem_path)
    return bool(dem.min() == dem.max())


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the training, validation and test split.")
    parser.add_argument(
        "--data", type=Path, default=Path("data/raw/bijie/Bijie-landslide-dataset")
    )
    parser.add_argument("--overlaps", type=Path, default=Path("splits/overlaps.csv"))
    parser.add_argument("--output", type=Path, default=Path("splits/split.csv"))
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()

    labels, blank = {}, []
    for name, pairs in find_pairs(options.data).items():
        for pair in pairs:
            if pair.sample_id in labels:
                raise SplitError(f"{pair.sample_id} is in both classes")
            if has_blank_dem(pair):
                blank.append(pair.sample_id)
            else:
                labels[pair.sample_id] = CLASS_FOLDERS[name]

    rows = make_split(labels, load_overlaps(options.overlaps), options.seed)
    save_split(rows, options.output)

    print(f"Left out, blank DEM: {', '.join(blank) or 'none'}")
    print(f"{'Part':<12}{'Landslide':>10}{'No landslide':>14}{'Total':>8}{'Landslide share':>17}")
    for part in PARTS:
        part_labels = [row.label for row in rows if row.part == part]
        yes, total = sum(part_labels), len(part_labels)
        print(f"{part:<12}{yes:>10}{total - yes:>14}{total:>8}{yes / total:>17.1%}")
    print(f"Saved {options.output}, SHA-256 {file_hash(options.output)}")


if __name__ == "__main__":
    main()
