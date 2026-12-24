"""Match each satellite image with its own DEM.

Files are matched by sample ID, never by their position in a folder. If
anything is missing or duplicated, we stop with an error instead of guessing.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


class PairingError(ValueError):
    """Raised when satellite images and DEMs do not match one to one."""


@dataclass(frozen=True)
class ImagePair:
    """One satellite image and the DEM of the same place."""

    sample_id: str
    rgb_path: Path
    dem_path: Path


def sample_id_from_path(path: Path) -> str:
    """Use the filename without its extension as the ID: "rgb/A.png" -> "A"."""
    return Path(path).stem


def pair_by_id(rgb_paths: Iterable[Path], dem_paths: Iterable[Path]) -> list[ImagePair]:
    """Return one pair per sample ID, sorted by ID.

    Call this separately for landslide and non-landslide images, because both
    folders could use the same filenames for different places.
    """
    rgb_by_id = _group_by_id(rgb_paths)
    dem_by_id = _group_by_id(dem_paths)

    problems = []
    if not rgb_by_id and not dem_by_id:
        problems.append("No files were given")
    problems += _find_duplicates("satellite image", rgb_by_id)
    problems += _find_duplicates("DEM", dem_by_id)

    # Subtracting sets gives the IDs found on one side but not the other.
    for sample_id in sorted(rgb_by_id.keys() - dem_by_id.keys()):
        problems.append(f"{sample_id}: satellite image has no DEM")
    for sample_id in sorted(dem_by_id.keys() - rgb_by_id.keys()):
        problems.append(f"{sample_id}: DEM has no satellite image")

    if problems:
        raise PairingError("Cannot pair the files:\n- " + "\n- ".join(problems))

    return [
        ImagePair(sample_id, rgb_by_id[sample_id][0], dem_by_id[sample_id][0])
        for sample_id in sorted(rgb_by_id)
    ]


def _group_by_id(paths: Iterable[Path]) -> dict[str, list[Path]]:
    """Collect paths under their ID, keeping repeats so we can report them."""
    groups = defaultdict(list)
    for path in paths:
        groups[sample_id_from_path(path)].append(Path(path))
    return groups


def _find_duplicates(kind: str, groups: dict[str, list[Path]]) -> list[str]:
    """Describe every ID that has more than one file."""
    return [
        f"{sample_id}: more than one {kind} ({', '.join(sorted(map(str, paths)))})"
        for sample_id, paths in sorted(groups.items())
        if len(paths) > 1
    ]
